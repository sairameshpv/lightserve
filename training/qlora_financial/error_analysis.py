"""Sort a model's wrong exam answers into kinds, by comparing the numbers its steps use with the
numbers in the gold calculation (FinQA test `program`, ConvFinQA dev `turn_program`, TAT-QA test
`derivation`). The kinds, checked in this order:

  not a calculation            the gold answer is a lookup or text, nothing to calculate
  units or scale               the result is off by a power of ten (millions vs units, % vs ratio)
  no working shown             a bare number where a calculation was needed
  right numbers, wrong method  every gold number is used, but combined the wrong way
  wrong numbers                at least one gold number is missing: the wrong row, year or cell

python -m training.qlora_financial.error_analysis --answers <exams/control/official/answers.jsonl>
"""

import math
import re

_NUM = re.compile(r"\d[\d,]*\.?\d*")


def _values(text: str) -> set:
    return {float(t.replace(",", "")) for t in _NUM.findall(text) if t.replace(",", "").rstrip(".")}


def gold_numbers(calc: str) -> set:
    """The numbers a gold program/derivation takes from the document: no constants (const_1000),
    no step references (#0), no TAT-QA percent factor (* 100)."""
    text = re.sub(r"const_m?\d+|#\d+", " ", calc or "")
    return _values(re.sub(r"[*/]\s*100\b", " ", text))


def _used_numbers(answer: str) -> set:
    """Numbers the working uses: v3 Step lines, or a v4 Formula line."""
    steps = " ".join(re.findall(r"(?:Step \d+|Formula): (.*)", answer))
    return _values(re.sub(r"the result of step \d+", " ", steps))


def _result(answer: str):
    """The answer's value: the calculator's, from its own steps, else its final number."""
    from training.qlora_financial.calculator import calculate
    if (calc := calculate(answer)) is not None:
        return calc[0]
    nums = _NUM.findall(answer.rsplit("Answer:", 1)[-1])
    return float(nums[-1].replace(",", "")) if nums else None


def classify(answer: str, gold: str, gold_nums: set) -> str:
    if not gold_nums:
        return "not a calculation"
    value = _result(answer)
    try:
        g = float(gold)
    except ValueError:
        g = None
    if value and g:
        k = math.log10(abs(value / g))
        if round(k) != 0 and abs(k - round(k)) < 0.01:
            return "units or scale"
    if not re.search(r"Step \d+:|Formula:", answer):
        return "no working shown"
    used = _used_numbers(answer)
    if all(any(math.isclose(n, u, rel_tol=1e-6) for u in used) for n in gold_nums):
        return "right numbers, wrong method"
    return "wrong numbers"


def gold_calcs(official_dir: str) -> dict:
    """Question id (as official_eval.py writes it) -> the gold program / derivation text."""
    import json
    from pathlib import Path
    d = Path(official_dir)
    out = {r["id"]: r["qa"]["program"] for r in json.load(open(d / "finqa_test.json"))}
    for r in json.load(open(d / "convfinqa_dev.json")):
        out.update({f"{r['id']}#{t}": p for t, p in enumerate(r["annotation"]["turn_program"])})
    for r in json.load(open(d / "tatqa_test.json")):
        out.update({q["uid"]: q["derivation"] if q["answer_type"] == "arithmetic" else "" for q in r["questions"]})
    return out


def main():
    import argparse, json, random
    from collections import Counter
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", required=True, help="official_eval.py's answers.jsonl")
    ap.add_argument("--official-dir", default="training/corpus_prep/data/official")
    ap.add_argument("--sample-out", help="write 30 random wrong answers here, for reading by hand")
    args = ap.parse_args()
    calcs = gold_calcs(args.official_dir)
    rows = [r for r in map(json.loads, open(args.answers)) if "error" not in r and not r["fair_calc"]]
    for r in rows:
        r["kind"] = classify(r["answer"], r["gold"], gold_numbers(calcs.get(r["id"], ""))) if r["numeric"] else "not a calculation"
    counts = Counter((r["source"], r["kind"]) for r in rows)
    kinds = sorted({k for _, k in counts})
    print(f"{len(rows)} wrong answers (fair checker + calculator)\n{'':28s}" + "".join(f"{s:>11s}" for s in ("ConvFinQA", "FinQA", "TAT-QA", "all")))
    for k in kinds:
        per = [counts[(s, k)] for s in ("ConvFinQA", "FinQA", "TAT-QA")]
        print(f"{k:28s}" + "".join(f"{n:11d}" for n in per) + f"{sum(per):7d} ({sum(per) / len(rows):.0%})")
    if args.sample_out:
        sample = random.Random(0).sample(rows, min(30, len(rows)))
        with open(args.sample_out, "w") as f:
            for r in sample:
                f.write(json.dumps({**{k: r[k] for k in ("id", "source", "kind", "gold", "answer")},
                                    "gold_calc": calcs.get(r["id"], "")}) + "\n")


if __name__ == "__main__":
    main()

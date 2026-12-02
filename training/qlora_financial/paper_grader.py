"""The papers' own graders, next to our checkers (official / fair / fair_calc):

  FinQA, ConvFinQA  execution accuracy, as in FinQA's code/evaluate/evaluate.py: the result,
                    rounded to 5 decimals, must equal the gold answer exactly (no 1% leeway).
                    "with the calculator": the result recomputed from the answer's own steps or
                    formula, like FinQA running the predicted program; without: the written number.
  TAT-QA            exact match and F1 from the official tatqa_metric.py (MIT, NExTplusplus/TAT-QA),
                    used unchanged: downloaded on first use, not copied into this repo. Text answers
                    get partial credit; case, articles, span order don't count; the scale word
                    (thousand / million / billion / percent) must match.

python -m training.qlora_financial.paper_grader <exams/MODEL/official/answers.jsonl ...>
"""

import re
import sys
from pathlib import Path

TATQA_RAW = "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/"
_SCALES = ("thousand", "million", "billion", "percent")
_NUMBER = re.compile(r"-?\$?\(?\d[\d,]*\.?\d*\)?%?")


def _final(answer: str) -> str:
    return answer.rsplit("Answer:", 1)[-1].strip().rstrip(".") if "Answer:" in answer else answer.strip().rstrip(".")


def split_prediction(answer: str):
    """(prediction, scale) as TAT-QA's scorer takes them: the final answer without its scale word
    ('15.7 percent' -> '15.7', 'percent'; '12.5%' -> '12.5', 'percent'), and several short items
    ('2019, 2018') as a list. Commas inside a number ('1,234') are not a split."""
    text, scale = _final(answer), ""
    for s in _SCALES:
        if re.search(rf"\s{s}$", text, flags=re.I):
            text, scale = text[: -len(s)].strip(), s
            break
    if text.endswith("%") and _NUMBER.fullmatch(text):
        text, scale = text[:-1], "percent"
    parts = [p.strip() for p in text.split(", ")]
    if len(parts) > 1 and all(len(p.split()) <= 3 for p in parts):
        return parts, scale
    return text, scale


def finqa_execution(answer: str, gold: str, calculator: bool = True) -> bool:
    """FinQA / ConvFinQA execution accuracy for one answer (see the module notes)."""
    from training.qlora_financial.calculator import calculate
    if gold.strip().lower() in ("yes", "no"):
        return _final(answer).lower().split()[:1] == [gold.strip().lower()]
    value = None
    if calculator and (calc := calculate(answer)) is not None:
        value = calc[0]
    elif nums := _NUMBER.findall(_final(answer)):
        s = nums[-1].replace(",", "").replace("$", "")
        neg = s.startswith("(") and s.endswith(")")
        s = s.strip("()")
        value = (float(s[:-1]) / 100 if s.endswith("%") else float(s)) * (-1 if neg else 1)
    try:
        return value is not None and round(value, 5) == round(float(gold), 5)
    except (ValueError, OverflowError):
        return False


def _tatqa_module(cache_dir: Path = Path.home() / ".cache" / "lightserve" / "tatqa_metric"):
    """The official tatqa_metric.py (+ its tatqa_utils.py), downloaded once."""
    import urllib.request
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name in ("tatqa_utils.py", "tatqa_metric.py"):
        if not (cache_dir / name).exists():
            part = cache_dir / (name + ".part")
            urllib.request.urlretrieve(TATQA_RAW + name, part)
            part.rename(cache_dir / name)
    if str(cache_dir) not in sys.path:
        sys.path.insert(0, str(cache_dir))
    import tatqa_metric
    return tatqa_metric


def tatqa_em_f1(answer: str, gold_question: dict):
    """(exact match, F1) from the official scorer for one answer; gold_question is the TAT-QA test
    question's annotation (answer, answer_type, scale)."""
    metric = _tatqa_module().TaTQAEmAndF1()
    prediction, scale = split_prediction(answer)
    metric(gold_question, prediction, scale)
    return metric._details[-1]["em"], metric._details[-1]["f1"]


def rescore(rows: list, tatqa_gold: dict, key: str = "answer") -> dict:
    """Per exam, the papers' scores in % (without / with the calculator) for saved answers;
    key="vote" scores the majority-vote answer (official_eval --samples) instead."""
    from training.qlora_financial.calculator import apply_calculator
    out = {}
    for src in ("FinQA", "ConvFinQA", "TAT-QA"):
        rs = [r for r in rows if r["source"] == src and "error" not in r and key in r]
        if not rs:
            continue
        if src == "TAT-QA":
            raw = [tatqa_em_f1(r[key], tatqa_gold[r["id"]]) for r in rs]
            calc = [tatqa_em_f1(apply_calculator(r[key]), tatqa_gold[r["id"]]) for r in rs]
            out[src] = {"n": len(rs), "em": _mean(e for e, _ in raw), "f1": _mean(f for _, f in raw),
                        "em_calc": _mean(e for e, _ in calc), "f1_calc": _mean(f for _, f in calc)}
        else:
            out[src] = {"n": len(rs), "exec": _mean(finqa_execution(r[key], r["gold"], False) for r in rs),
                        "exec_calc": _mean(finqa_execution(r[key], r["gold"]) for r in rs)}
    return out


def _mean(xs) -> float:
    xs = list(xs)
    return round(100 * sum(xs) / len(xs), 1)


def main():
    import argparse, json
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("answers", nargs="+", help="official_eval.py answers.jsonl files")
    ap.add_argument("--official-dir", default="training/corpus_prep/data/official")
    ap.add_argument("--key", default="answer", choices=["answer", "vote"],
                    help="vote: score the majority-vote answer (answers from official_eval --samples)")
    args = ap.parse_args()
    gold = {q["uid"]: q for d in json.load(open(Path(args.official_dir) / "tatqa_test.json")) for q in d["questions"]}
    for path in args.answers:
        r = rescore([json.loads(l) for l in open(path)], gold, args.key)
        print(Path(path).parent.parent.name, json.dumps(r))


if __name__ == "__main__":
    main()

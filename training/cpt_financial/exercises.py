"""Reading that teaches answering: library passages followed by worked exercises about them.

A big model writes short exercises for each passage (3 numeric, in the v3 step format, and 1
answered by a phrase copied from the passage); a calculator and a few rules check them; the
passages, each followed by its checked exercises, are written back as library-format token files
for pretrain.py (the "reading comprehension" recipe of Cheng et al., 2023/2024).

  synth: passages -> exercises (vLLM servers) -> JSONL (resumes: passages already done are skipped)
  build: JSONL -> three reading folders: E (pages + exercises), P (the same pages plain, topped up
         with more pages to the same size), each with a slice of web text and the check pages.
"""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from training.qlora_financial.calculator import calculate
from training.qlora_financial.verify_finetune import _NUMBER_RE, numbers_match

PROMPT = """Below is a passage from a company's annual report (10-K).

Write 4 exercises about it, for a student learning to read financial reports:
- up to 3 that need arithmetic on dollar amounts, percentages or counts written in the passage
  (a change, a percent change, a ratio, a sum or an average; never arithmetic on years). Write
  fewer if the passage doesn't have enough such amounts. Answer in steps, one operation per
  step, in exactly this form (A and B stand for numbers copied exactly from the passage):
  Step 1: subtract A and B.
  Step 2: divide the result of step 1 and B.
  Answer: <the plain result, no units>
  (operations: add, subtract, multiply, divide; always "<operation> X and Y")
- 1 asking what, which or who, answered by a short phrase copied word for word from the passage.

Use exactly this layout and nothing else:
Q: <question>
A: <steps, then the Answer: line>

Passage:
{passage}"""

HEADER = "Questions about this passage:"


def numbers_in(text: str) -> set:
    """Every number written in the text, as floats ('$13,894' -> 13894.0, '7.4 million' -> 7.4)."""
    return {float(m["num"].replace(",", "")) for m in _NUMBER_RE.finditer(text)}


def amounts_in(text: str) -> set:
    """The numbers that aren't years (whole numbers 1900-2100): what arithmetic can use."""
    return {x for x in numbers_in(text) if not (x.is_integer() and 1900 <= x <= 2100)}


def _tidy_steps(a: str) -> str:
    """Steps rewritten into the calculator's form, without changing their arithmetic: 'divide X by Y'
    -> 'divide X and Y', no '$' or scale words ('$129 million' -> '129'), '90 percent' -> '90%',
    and empty steps ('Step 2: None needed.') dropped."""
    lines = []
    for line in a.split("\n"):
        m = re.match(r"Step \d+: (.*)", line)
        if m:
            body = m[1]
            if re.match(r"(?i)none\b", body):
                continue
            body = re.sub(r"^(divide|multiply) (.+?) by ", r"\1 \2 and ", body)
            body = re.sub(r"\s*\b(thousand|million|billion)\b", "", body.replace("$", ""))
            line = f"Step {len([l for l in lines if l.startswith('Step ')]) + 1}: " + body.replace(" percent", "%")
        lines.append(line)
    return "\n".join(lines)


def parse(raw: str) -> list:
    """The model's reply as [{"q", "a"}]: each 'Q:' line with the 'A:' block after it."""
    out = []
    for block in re.split(r"(?m)^Q: ", raw)[1:]:
        if "\nA: " not in block:
            continue
        q, a = block.split("\nA: ", 1)
        a = a.strip()
        if "Answer:" not in a and "Step 1:" not in a:  # a copied phrase, written without its label
            a = f"Answer: {a}"
        if re.match(r"(Step 1: None|No calculation)", a) and "Answer:" in a:  # a number read off the page
            a = "Answer: " + a.rsplit("Answer:", 1)[1].strip()
        a = _tidy_steps(a)
        out.append({"q": q.strip(), "a": a})
    return out


def _step_numbers(answer: str) -> set:
    """Numbers used in the steps, without step references ('the result of step 1')."""
    steps = " ".join(re.findall(r"Step \d+: (.*)", answer))
    return numbers_in(re.sub(r"step \d+", "", steps))


def verify(passage: str, ex: dict) -> bool:
    """Keep an exercise only if it checks out against the passage:
    - with steps: the calculator can run them, every number in them is in the passage (or 1-4, 100), and the
      stated answer is within 1% of the calculator's result;
    - without steps: a number from the passage (not a year), or a short phrase (up to 15 words)
      copied from it."""
    a = ex["a"]
    if "Answer:" not in a:
        return False
    final = a.rsplit("Answer:", 1)[1].strip()
    if "Step 1:" not in a:
        if re.fullmatch(r"\(?-?\$?[\d,]*\.?\d+%?\)?", final):  # a number read off the page, not a year
            return float(final.strip("()$%").replace(",", "")) in amounts_in(passage)
        final = final.rstrip(".")
        return len(final) >= 3 and len(final.split()) <= 15 and final.lower() in passage.lower()
    result = calculate(a)
    stated = [float(m["num"].replace(",", "")) * (-1 if m["neg"] else 1) for m in _NUMBER_RE.finditer(final)]
    if result is None or not stated:
        return False
    have = numbers_in(passage) | {1.0, 2.0, 3.0, 4.0, 100.0}  # averages and percents need these
    used = _step_numbers(a)
    if not all(x in have for x in used) or not used & amounts_in(passage):  # not on years alone
        return False
    return numbers_match(stated[-1], result[0]) and math.isfinite(result[0])


def render(passage: str, exercises: list) -> str:
    """The passage, then its exercises, as the model will read them."""
    body = "\n\n".join(f"Q: {e['q']}\nA: {e['a']}" for e in exercises)
    return f"{passage}\n\n{HEADER}\n\n{body}"


def write_bin(texts: list, tok, path) -> int:
    """Library format: each text's token ids then the end-of-document marker, as uint32.
    Returns the number of tokens written."""
    ids = []
    for t in texts:
        ids += tok.encode(t, add_special_tokens=False) + [tok.eos_token_id]
    np.array(ids, dtype=np.uint32).tofile(path)
    return len(ids)


def pick_passages(paths, tok, n: int, length: int, seed: int, min_numbers: int = 6) -> list:
    """Up to n passages of `length` tokens from random spots in the library files, never across
    two reports (no end-of-document marker inside), with at least `min_numbers` amounts (not years).
    Spots are tried in a fixed random order, so the same seed gives the same passages."""
    files = [np.memmap(p, dtype=np.uint32, mode="r") for p in paths]
    rng = np.random.default_rng(seed)
    out, tries = [], 0
    while len(out) < n and tries < 20 * n:
        tries += 1
        f = files[rng.integers(len(files))]
        if len(f) <= length:
            continue
        s = int(rng.integers(0, len(f) - length))
        ids = np.asarray(f[s:s + length])
        if (ids == tok.eos_token_id).any():
            continue
        text = tok.decode(ids.tolist()).strip()
        if len(amounts_in(text)) >= min_numbers:
            out.append(text)
    return out


def synth(args):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from transformers import AutoTokenizer
    from training.qlora_financial.sample_eval import chat
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    passages = pick_passages(sorted(Path(args.corpus_dir).glob("train_*.bin")), tok, args.n,
                             args.length, args.seed)
    out = Path(args.out)
    done = {json.loads(l)["passage"] for l in out.open()} if out.exists() else set()
    todo = [p for p in passages if p not in done]
    urls = args.urls.split(",")
    print(f"{len(passages)} passages, {len(done)} already done, {len(todo)} to go", flush=True)

    def one(i, p):
        raw = chat(urls[i % len(urls)], [{"role": "user", "content": PROMPT.format(passage=p)}], 1,
                   args.temperature, max_tokens=600, model="synth")[0]
        exs = parse(raw)
        return {"passage": p, "raw": raw, "n_parsed": len(exs), "kept": [e for e in exs if verify(p, e)]}

    kept = total = 0
    with out.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(one, i, p) for i, p in enumerate(todo)]
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                row = fut.result()
            except Exception as e:  # one failed request shouldn't stop the batch
                print("request failed:", e, flush=True)
                continue
            f.write(json.dumps(row) + "\n")
            kept += len(row["kept"]); total += row["n_parsed"]
            if k % 500 == 0 or k == len(futs):
                f.flush()
                print(f"{k}/{len(futs)} passages, exercises kept {kept}/{total}", flush=True)


def build(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rows = [json.loads(l) for l in open(args.exercises)]
    rows = [r for r in rows if len(r["kept"]) >= 2]  # a passage needs at least 2 checked exercises
    root = Path(args.out_root)
    corpus = Path(args.corpus_dir)
    stats = {"passages": len(rows), "exercises": sum(len(r["kept"]) for r in rows)}
    for arm in ("E", "P"):
        d = root / arm
        d.mkdir(parents=True, exist_ok=True)
        for v in sorted(corpus.glob("val_*.bin")):  # the fixed check pages pretrain.py scores
            if not (d / v.name).exists():
                (d / v.name).symlink_to(v)
    stats["E_tokens"] = write_bin([render(r["passage"], r["kept"]) for r in rows], tok, root / "E" / "train_000.bin")
    plain = [r["passage"] for r in rows]
    stats["P_tokens"] = write_bin(plain, tok, root / "P" / "train_000.bin")
    # top P up to E's size with other library passages (different seed, so different spots)
    need = stats["E_tokens"] - stats["P_tokens"]
    extra, got = [], 0
    if need > 0:
        for p in pick_passages(sorted(corpus.glob("train_*.bin")), tok, len(rows), args.length,
                               args.seed + 1, min_numbers=0):
            extra.append(p); got += len(tok.encode(p, add_special_tokens=False)) + 1
            if got >= need:
                break
        stats["P_tokens"] += write_bin(extra, tok, root / "P" / "train_001.bin")
    # web text: share/(1-share) of the 10-K part, the same slice for both arms
    gen_n = int(stats["E_tokens"] * args.general_share / (1 - args.general_share))
    gen = np.memmap(sorted(corpus.glob("gen_*.bin"))[0], dtype=np.uint32, mode="r")[:gen_n]
    for arm in ("E", "P"):
        np.asarray(gen).tofile(root / arm / "gen_000.bin")
    stats["general_tokens"] = int(len(gen))
    print(json.dumps(stats))
    (root / "build_stats.json").write_text(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth")
    s.add_argument("--corpus-dir", default="/home/ubuntu/corpus")
    s.add_argument("--tokenizer", default="/home/ubuntu/models/Meta-Llama-3-8B")
    s.add_argument("--urls", default="http://localhost:8100,http://localhost:8101")
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--length", type=int, default=1200, help="passage length in tokens")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--temperature", type=float, default=0.7)
    s.add_argument("--workers", type=int, default=256)
    s.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--exercises", required=True)
    b.add_argument("--corpus-dir", default="/home/ubuntu/corpus")
    b.add_argument("--tokenizer", default="/home/ubuntu/models/Meta-Llama-3-8B")
    b.add_argument("--out-root", required=True)
    b.add_argument("--length", type=int, default=1200)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--general-share", type=float, default=0.3)
    args = ap.parse_args()
    synth(args) if args.cmd == "synth" else build(args)


if __name__ == "__main__":
    main()

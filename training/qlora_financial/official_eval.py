"""Official exams: FinQA test (1,147), ConvFinQA dev (the test set's answers are private, so papers
report dev too; every turn), TAT-QA test (gold version). Each question is laid out the way the
fine-tune saw that dataset (system prompt + user text), answered once with greedy decoding by a
vLLM server, and graded three ways:

  official   - our 1% number checker (verify_finetune.numbers_match); text answers: same words
  fair       - the fair checker (0.1%, or the same once rounded; sample_eval.match_variant "fair")
  fair_calc  - fair, after the calculator re-does the answer's own Step lines

Layouts: ConvFinQA exactly as FinGPT's training copy (rebuilt from the original files: 11,104 of
11,104 training turns identical); FinQA's training copy used 6 random table styles, so one of
them is used for all, the plain pipe table; TAT-QA as prepare_dataset.load_tatqa.
Not here: exact match as FinBen reports it, and an AI judge for sentence answers.

python -m training.qlora_financial.official_eval --url http://localhost:8000 --model v3 --out-dir ...
"""

import re

from training.qlora_financial.prepare_dataset import SYSTEM_PROMPT, render_table

CONV_INSTRUCTION = ("Read the following texts and table with financial data from an S&P 500 earnings report "
                    "carefully.Based on the question-answer history (if provided), answer the last question. "
                    "The answer may require mathematical calculation based on the data provided.\n")


def _question(qid: str, source: str, user: str, gold) -> dict:
    return {"id": qid, "source": source, "gold": str(gold),
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]}


def build_finqa(records) -> list:
    out = []
    for d in records:
        table = "\n".join(" | ".join(row) for row in d["table"])
        user = (f"{' '.join(d['pre_text'])}\n\n{table}\n\n{' '.join(d['post_text'])}\n\n"
                f"Question: {d['qa']['question']}")
        out.append(_question(d["id"], "FinQA", user, d["qa"]["exe_ans"]))
    return out


def build_convfinqa(records) -> list:
    out = []
    for d in records:
        a = d["annotation"]
        table = "<table class='wikitable'>" + "".join(
            f"<tr><td>{i + 1}</td>" + "".join(f"<td>{c if c.strip() else '-'}</td>" for c in row) + "</tr>"
            for i, row in enumerate(d["table"])) + "</table>"
        context = f"{' '.join(d['pre_text'])} {table} {' '.join(d['post_text'])}"
        for t, (q, ans) in enumerate(zip(a["dialogue_break"], a["exe_ans_list"])):
            history = "".join(f"Question: {hq}\nAnswer: {ha}\n"
                              for hq, ha in zip(a["dialogue_break"][:t], a["exe_ans_list"][:t]))
            out.append(_question(f"{d['id']}#{t}", "ConvFinQA", f"{CONV_INSTRUCTION}\n\n{context}\n{history}Question: {q}\n", ans))
    return out


def build_tatqa(records) -> list:
    out = []
    for d in records:
        table = render_table(d["table"].get("table", d["table"]))
        paragraphs = {p["order"]: p["text"] for p in d["paragraphs"]}
        for q in d["questions"]:
            rel = "\n".join(paragraphs[int(o)] for o in q.get("rel_paragraphs") or [] if int(o) in paragraphs)
            ans = ", ".join(map(str, q["answer"])) if isinstance(q["answer"], list) else q["answer"]
            gold = ans if not q.get("scale") or q["scale"] == "None" else f"{ans} {q['scale']}"
            out.append(_question(q["uid"], "TAT-QA", f"Table:\n{table}\n\n{rel}\n\nQuestion: {q['question']}", gold))
    return out


def _words(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9.%]+", " ", text.lower()).split()).strip(" .")


def grade(answer: str, gold: str) -> dict:
    """Right or wrong under each checker. Gold with one number = numeric question; otherwise the
    final answer must have the same words (case, punctuation and spacing ignored)."""
    from training.qlora_financial.calculator import apply_calculator
    from training.qlora_financial.sample_eval import match_variant
    from training.qlora_financial.verify_finetune import _SINGLE_NUMBER_RE, _final_answer
    if not _SINGLE_NUMBER_RE.fullmatch(gold.strip()):
        same = _words(_final_answer(answer)) == _words(gold)
        return {"numeric": False, "official": same, "fair": same, "fair_calc": same}
    return {"numeric": True, "official": match_variant(answer, gold, "official"),
            "fair": match_variant(answer, gold, "fair"),
            "fair_calc": match_variant(apply_calculator(answer), gold, "fair")}


def vote(answers: list) -> str:
    """Majority vote over sampled answers: each answer's key is its final number after the
    calculator (numbers within 1% are one group, as sample_eval.majority_vote), else its words;
    the most common key wins (ties: first seen) and its first answer is returned, so any grader
    can score it."""
    import math
    from training.qlora_financial.calculator import apply_calculator
    from training.qlora_financial.verify_finetune import _final_answer, parse_number
    groups = []  # [key, count, first answer]
    for a in answers:
        x = parse_number(apply_calculator(a))
        key = x if x is not None else _words(_final_answer(a))
        for g in groups:
            if g[0] == key or (x is not None and isinstance(g[0], float)
                               and math.isclose(x, g[0], rel_tol=0.01, abs_tol=1e-6)):
                g[1] += 1
                break
        else:
            groups.append([key, 1, a])
    return max(groups, key=lambda g: g[1])[2] if groups else ""


def vote_grades(samples: list, gold: str) -> dict:
    """The voted answer and its grades as vote_official / vote_fair / vote_fair_calc."""
    v = vote(samples)
    return {"vote": v, **{f"vote_{k}": ok for k, ok in grade(v, gold).items() if k != "numeric"}}


BUILDERS = {"finqa_test.json": build_finqa, "convfinqa_dev.json": build_convfinqa, "tatqa_test.json": build_tatqa}


def _pct(rows: list, key: str):
    return round(100 * sum(r[key] for r in rows) / len(rows), 1) if rows else None


def summarize(rows: list) -> dict:
    """Per exam: scores over the answered questions (failed requests are counted, not scored),
    and "clean" scores without the questions our fine-tune trained on (None if there are none)."""
    out = {}
    for src in sorted({r["source"] for r in rows}):
        rs = [r for r in rows if r["source"] == src and "error" not in r]
        clean = [r for r in rs if not r.get("seen")]
        voted = [k for k in ("vote_official", "vote_fair", "vote_fair_calc") if rs and all(k in r for r in rs)]
        out[src] = {"n": len(rs), "errors": sum(r["source"] == src and "error" in r for r in rows),
                    "numeric": sum(r["numeric"] for r in rs), "seen_in_training": len(rs) - len(clean),
                    **{k: _pct(rs, k) for k in ("official", "fair", "fair_calc")},
                    **{f"clean_{k}": _pct(clean, k) for k in ("official", "fair", "fair_calc")},
                    **{k: _pct(rs, k) for k in voted}}  # only with --samples
    return out


def main():
    import argparse, json, time
    from concurrent.futures import Future, ThreadPoolExecutor, as_completed
    from pathlib import Path
    from training.qlora_financial.sample_eval import chat
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", required=True, help="served model name, e.g. v3 or base-sft")
    ap.add_argument("--official-dir", default="training/corpus_prep/data/official")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, help="first N questions per set (trial run)")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--train-file", default="training/qlora_financial/data/train.jsonl",
                    help="fine-tuning data: official questions found in it word for word are marked seen")
    ap.add_argument("--samples", type=int, default=0,
                    help="also N sampled answers per question and their majority vote (vote_* scores)")
    ap.add_argument("--temperature", type=float, default=0.7, help="for --samples (sample_eval's default)")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    questions = [q for name, build in BUILDERS.items()
                 for q in build(json.loads((Path(args.official_dir) / name).read_text()))[:args.limit]]
    # Checked 2026-11-30: 37 FinQA test + 1 TAT-QA test questions are in our training copy verbatim.
    seen = ({json.loads(line)["messages"][1]["content"] for line in open(args.train_file)}
            if Path(args.train_file).exists() else set())
    print(f"{len(questions)} questions, {sum(q['messages'][1]['content'] in seen for q in questions)} seen in training")

    def answer(q):
        row = {"id": q["id"], "source": q["source"], "gold": q["gold"], "seen": q["messages"][1]["content"] in seen}
        for attempt in range(3):  # a failed request is retried, then recorded, never fatal
            try:
                a = chat(args.url, q["messages"], 1, 0.0, max_tokens=512, model=args.model)[0]
                if args.samples:
                    s = chat(args.url, q["messages"], args.samples, args.temperature, max_tokens=512, model=args.model)
                    row = {**row, "samples": s, **vote_grades(s, q["gold"])}
                return {**row, "answer": a, **grade(a, q["gold"])}
            except Exception as e:  # HTTP error, timeout, dropped connection
                err = f"{type(e).__name__}: {e}"
                time.sleep(5 * (attempt + 1))
        return {**row, "error": err}

    # Each answer is written as it arrives, so a crash keeps the work; a rerun skips answered ids
    # (failed ones are asked again).
    path = out / "answers.jsonl"
    done = {r["id"]: r for r in map(json.loads, open(path))} if path.exists() else {}
    done = {i: r for i, r in done.items() if "error" not in r}
    todo = [q for q in questions if q["id"] not in done]
    print(f"{len(done)} already answered, {len(todo)} to ask")
    with ThreadPoolExecutor(args.concurrency) as pool, open(path, "a") as f:
        for row in map(Future.result, as_completed([pool.submit(answer, q) for q in todo])):
            f.write(json.dumps(row) + "\n")
            f.flush()
            done[row["id"]] = row
    wanted = {q["id"] for q in questions}
    rows = [r for i, r in done.items() if i in wanted]
    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps({"model": args.model, "results": summary}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

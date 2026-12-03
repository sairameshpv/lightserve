"""Questions worth practising on for GRPO: the model answers each one 8 times; only questions where
some answers are right and some wrong are kept (GRPO learns nothing when all 8 score the same).
Default questions: the numeric ones of the validation split, which the fine-tune never trained on
(Dec 3: practice questions from its own training split scored alike in 91% of groups).

python -m training.qlora_financial.rl_filter --url http://localhost:8000 --model mix50 --out rows.jsonl
"""

from training.qlora_financial.grpo import rl_score


def pick_mixed(rows: list, sample) -> tuple:
    """(kept rows, counts). `sample(messages)` returns the model's answers to system + question."""
    kept, stats = [], {"all_right": 0, "all_wrong": 0, "mixed": 0}
    for r in rows:
        scores = [rl_score(a, r["messages"][2]["content"]) for a in sample(r["messages"][:2])]
        kind = "all_right" if min(scores) == 1 else "all_wrong" if max(scores) == 0 else "mixed"
        stats[kind] += 1
        if kind == "mixed":
            kept.append(r)
    return kept, stats


def main():
    import argparse, json
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from training.qlora_financial.rl_data import numeric_rows
    from training.qlora_financial.sample_eval import chat
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="training/qlora_financial/data/v3/val.jsonl")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = numeric_rows(Path(args.data))
    with ThreadPoolExecutor(64) as pool:  # all answers first (in parallel), then the same pick_mixed
        answers = list(pool.map(lambda r: chat(args.url, r["messages"][:2], args.n, 1.0, max_tokens=512,
                                                model=args.model), rows))
    by_question = {r["messages"][1]["content"]: a for r, a in zip(rows, answers)}
    kept, stats = pick_mixed(rows, lambda messages: by_question[messages[1]["content"]])
    with open(args.out, "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} questions: {stats}; kept {len(kept)} -> {args.out}")


if __name__ == "__main__":
    main()

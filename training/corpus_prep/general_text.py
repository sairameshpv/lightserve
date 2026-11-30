"""General text for the reading library, so the model doesn't forget everyday language while it
reads 10-Ks ("replay"). Takes the start of FineWeb-Edu's 10B-token sample (educational web pages,
filtered by Hugging Face) and writes gen_*.bin next to the filings, same format (uint32, base
tokenizer, <|end_of_text|> after each page). pretrain.py picks pages from files in proportion to
their size, so the share is set by how much is written here: 15% = 0.15 / 0.85 x the filings.

Run after prepare_corpus.py: python -m training.corpus_prep.general_text --corpus-dir ~/corpus
"""


DATASET, CONFIG = "HuggingFaceFW/fineweb-edu", "sample-10BT"


def token_budget(corpus_dir, share: float) -> int:
    """General tokens so they are `share` of all study tokens (train_*.bin + these)."""
    from pathlib import Path
    filings = sum(p.stat().st_size // 4 for p in Path(corpus_dir).glob("train_*.bin"))
    return round(filings * share / (1 - share))


def write_general(encoded, writer, budget: int):
    """Write whole documents (token arrays) until `budget` tokens; returns (documents, tokens)."""
    docs = tokens = 0
    for ids in encoded:
        if tokens >= budget:
            break
        writer.write_ids(ids)
        docs, tokens = docs + 1, tokens + len(ids)
    return docs, tokens


_WRITER = None  # each worker's encoder


def _init():
    import os
    os.environ["TOKENIZERS_PARALLELISM"] = "false"  # the pool is the parallelism
    from transformers import AutoTokenizer
    from training.corpus_prep.prepare_corpus import ShardWriter, TOKENIZER
    global _WRITER
    _WRITER = ShardWriter(None, None, AutoTokenizer.from_pretrained(TOKENIZER))


def _encode(text: str):
    return _WRITER.encode(text)


def main():
    import argparse, json, os, time
    from multiprocessing import Pool
    from pathlib import Path
    from datasets import load_dataset
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus-dir", required=True, help="prepare_corpus.py's output (train_*.bin)")
    ap.add_argument("--share", type=float, default=0.15, help="general text's share of all study tokens")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    out = Path(args.corpus_dir)
    assert not list(out.glob("gen_*.bin")), "gen_*.bin already there: delete them first"
    budget = token_budget(out, args.share)
    print(f"budget: {budget:,} general tokens ({args.share:.0%} of the study pages)")
    t0 = time.perf_counter()
    texts = (row["text"] for row in load_dataset(DATASET, CONFIG, split="train", streaming=True))
    _init()
    from training.corpus_prep.prepare_corpus import ShardWriter
    writer = ShardWriter(out, "gen", _WRITER.tok)
    with Pool(args.workers, _init) as pool:
        docs, tokens = write_general(pool.imap(_encode, texts, chunksize=64), writer, budget)
        pool.terminate()  # stop the workers still encoding past the budget
    writer.close()
    stats = {"dataset": f"{DATASET}/{CONFIG}", "documents": docs, "tokens": tokens,
             "share": args.share, "seconds": round(time.perf_counter() - t0), "files": writer.shards}
    (out / "general_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "files"}), flush=True)
    # The streaming reader's background download threads crash Python's normal shutdown ("Fatal
    # Python error: PyGILState_Release", seen on the loader); everything is written and closed by
    # now, so leave without that shutdown.
    os._exit(0)


if __name__ == "__main__":
    main()

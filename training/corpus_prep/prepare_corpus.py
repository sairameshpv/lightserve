"""Builds a financial pretraining corpus from SEC 10-K filings (EDGAR-CORPUS on
Hugging Face, eloukas/edgar-corpus, Apache-2.0): download, clean, filter,
deduplicate, decontaminate against the fine-tuning eval data, tokenize.

Streams one filing at a time, in two passes (pass 1 takes notes, pass 2
writes the survivors' tokens), so the ~10 GB of raw text never sits in memory.

Run (try a small sample first):
    python3 -m training.corpus_prep.prepare_corpus --years 2019 --max-docs 200
"""

import argparse
import json
import re
import unicodedata

# Whole lines that carry no content: page numbers ("12", "- 12 -", "Page 12", "F-3") and "Table of Contents".
# At most 3 digits, so a year standing alone on a line (a table's column heading, "2019") is kept.
JUNK_LINE = re.compile(r"(?i)^(-?\s*\d{1,3}\s*-?|page\s+\d{1,3}|[a-z]-\d{1,3}|table\s+of\s+contents)$")


def clean(text: str) -> str:
    """NFKC normalization (non-breaking/odd spaces -> plain space, ligatures like "ﬁ" -> "fi"),
    spaces collapsed within each line, junk lines dropped, at most one blank line in a row."""
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in unicodedata.normalize("NFKC", text).split("\n")]
    text = "\n".join(ln for ln in lines if not JUNK_LINE.match(ln))
    return re.sub(r"\n{3,}", "\n\n", text).strip()

REPO = "eloukas/edgar-corpus"
# 10-K items in filing order; each section's text already starts with its own heading ("Item 1. Business").
SECTIONS = ["1", "1A", "1B", "2", "3", "4", "5", "6", "7", "7A", "8", "9", "9A", "9B", "10", "11", "12", "13", "14", "15"]


MIN_WORDS = 200                 # shorter than about a page: an empty shell of headings
MEAN_WORD_LEN = (3, 10)         # outside this: mostly symbols, codes or run-together text
MIN_ALPHA_WORD_FRAC = 0.6       # share of words with a letter in them; numbers-only text is a table dump
# Share of the text (by characters) inside lines that repeat an earlier line. By characters, not
# line count: 10-Ks repeat short page headers ("Notes to Consolidated Financial Statements",
# the company name) and "•" bullets on every page, which made genuine reports fail a per-line rule.
MAX_REPEATED_CHAR_FRAC = 0.2


def quality_problem(text: str):
    """Why a (cleaned) filing is junk, or None if it passes. Gopher-style rules (Rae et al. 2021)."""
    words = text.split()
    if len(words) < MIN_WORDS:
        return "too_few_words"
    if not MEAN_WORD_LEN[0] <= sum(map(len, words)) / len(words) <= MEAN_WORD_LEN[1]:
        return "odd_word_length"
    if sum(any(c.isalpha() for c in w) for w in words) / len(words) < MIN_ALPHA_WORD_FRAC:
        return "few_alpha_words"
    seen, repeated_chars = set(), 0
    for ln in text.split("\n"):
        if ln in seen:
            repeated_chars += len(ln)
        seen.add(ln)
    if repeated_chars / len(text) > MAX_REPEATED_CHAR_FRAC:
        return "repeated_lines"
    return None


def text_hash(text: str) -> bytes:
    import hashlib
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def is_exact_copy(text_or_hash, seen: set) -> bool:
    """True if this exact (cleaned) text was seen before; otherwise remembers it. Stores a 16-byte
    fingerprint (BLAKE2b hash) per filing, not the text: ~60k filings cost a few MB of memory.
    Takes the text, or its text_hash() already computed by a worker process."""
    h = text_or_hash if isinstance(text_or_hash, bytes) else text_hash(text_or_hash)
    if h in seen:
        return True
    seen.add(h)
    return False


NUM_PERM, SHINGLE = 128, 5  # 128 MinHash values per filing; 5-word overlapping pieces ("shingles")
_rng = __import__("numpy").random.default_rng(0)
_A = _rng.integers(1, 2**63, NUM_PERM, dtype="uint64") | 1  # odd multipliers: 128 independent hash functions
_B = _rng.integers(0, 2**63, NUM_PERM, dtype="uint64")


def minhash(text: str):
    """MinHash signature: for each of 128 hash functions, the smallest hash over the filing's
    5-word shingles. Two filings agree on a given value with probability = their Jaccard similarity
    (shared shingles / all shingles). Vectorized with numpy; uint64 arithmetic wraps around on purpose."""
    import zlib
    import numpy as np
    w = np.array([zlib.crc32(t.encode()) for t in text.lower().split()], dtype="uint64")
    n = max(len(w) - SHINGLE + 1, 1)
    sh = np.zeros(n, dtype="uint64")
    for k in range(min(SHINGLE, len(w))):  # shingle hash = word hashes combined by position
        sh = sh * np.uint64(1_000_003) + w[k:k + n]
    sig = np.full(NUM_PERM, np.iinfo("uint64").max, dtype="uint64")
    for i in range(0, n, 8192):  # blocks bound memory: 8192 shingles x 128 = 8 MB
        sig = np.minimum(sig, (sh[i:i + 8192, None] * _A + _B).min(axis=0))
    return (sig >> np.uint64(32)).astype("uint32")  # top 32 bits: the well-mixed part


BANDS, ROWS = 16, 8      # 16 x 8 = 128: two filings become candidates if any band of 8 values matches
NEAR_COPY = 0.8          # estimated Jaccard similarity at or above which a filing counts as a near-copy


class NearCopyIndex:
    """LSH ("locality-sensitive hashing") over MinHash signatures. Each kept filing is filed under 16
    band keys; a new filing is compared only with filings sharing a band key (likely similar ones),
    not with every filing. Streaming, keep-first: a near-copy of a kept filing is dropped and not
    indexed. Memory: 128 x 4 bytes per kept filing (~20 MB for 40k)."""

    def __init__(self):
        self.buckets = [dict() for _ in range(BANDS)]
        self.sigs = []

    def check_and_add(self, sig):
        """Index of the kept filing this one nearly copies (and its similarity), or None and keep it."""
        keys = [sig[b * ROWS:(b + 1) * ROWS].tobytes() for b in range(BANDS)]
        candidates = {i for b, k in enumerate(keys) for i in self.buckets[b].get(k, ())}
        for i in candidates:
            sim = float((self.sigs[i] == sig).mean())
            if sim >= NEAR_COPY:
                return i, sim
        for b, k in enumerate(keys):
            self.buckets[b].setdefault(k, []).append(len(self.sigs))
        self.sigs.append(sig)
        return None


MIN_SENTENCE_CHARS = 60  # shorter sentences ("in millions", "see note 5") are shared by everyone
SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+|\n")  # also splits FinQA's spaced-out " . " sentences


def sentence_keys(text: str) -> set:
    """Long sentences reduced to lowercase letters and digits, so the same sentence compares equal
    however it was spaced or punctuated (FinQA writes "( in millions )", 10-Ks "(in millions)").
    Same idea as qlora_financial/prepare_dataset.py's _long_sentences."""
    keys = (re.sub(r"[^a-z0-9]+", "", s.lower()) for s in SENTENCE_END.split(text))
    return {k for k in keys if len(k) >= MIN_SENTENCE_CHARS}


def load_eval_sentences(paths) -> set:
    """Sentence keys of the fine-tuning eval data (the user message holds the report text)."""
    out = set()
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                out |= sentence_keys(json.loads(line)["messages"][1]["content"])
    return out


OFFICIAL = {  # the official exams we will report scores on: (format, where the file comes from)
    "finqa_test.json": ("finqa", "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/test.json"),
    "convfinqa_dev.json": ("finqa", "zip:training/qlora_financial/data/convfinqa_original/data.zip:data/dev.json"),
    "tatqa_test.json": ("tatqa", "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/"
                                 "dataset_raw/tatqa_dataset_test_gold.json")}


def official_report_texts(records, fmt: str):
    """The report text of each official exam question: FinQA/ConvFinQA keep it as sentence lists
    before and after the table, TAT-QA as paragraphs."""
    for r in records:
        parts = r["pre_text"] + r["post_text"] if fmt == "finqa" else [p["text"] for p in r["paragraphs"]]
        yield "\n".join(parts)


def load_official_sentences(cache_dir) -> set:
    """Sentence keys of all official exams; each file is fetched once into cache_dir (a few MB)."""
    import urllib.request, zipfile
    from pathlib import Path
    cache_dir, out = Path(cache_dir), set()
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name, (fmt, src) in OFFICIAL.items():
        path = cache_dir / name
        if not path.exists():  # fetched under a temporary name, renamed once complete
            part = path.with_suffix(".part")
            if src.startswith("zip:"):
                _, zpath, member = src.split(":")
                part.write_bytes(zipfile.ZipFile(Path(__file__).parents[2] / zpath).read(member))
            else:
                urllib.request.urlretrieve(src, part)
            part.rename(path)
        for text in official_report_texts(json.loads(path.read_text(encoding="utf-8")), fmt):
            out |= sentence_keys(text)
    return out


MAX_LEAK_COMPANIES = 2  # an eval sentence found in more companies' filings than this is boilerplate


class EvalOverlap:
    """Decontamination in two steps. Pass 1: note() records which eval sentences each filing
    contains, and which companies (CIKs) contain each sentence. Between passes: contaminated() =
    filings sharing at least one *rare* eval sentence (found in <= MAX_LEAK_COMPANIES companies).
    Counting companies, not filings: one company's yearly reports repeat its own sentences, and
    those are all the same leak. Boilerplate (e.g. the Item 5 title, in 971 of 1,359 sample filings)
    is common to many companies and ignored."""

    def __init__(self, eval_sentences: set):
        self.eval, self.by_filing, self.companies = eval_sentences, {}, {}

    def note(self, filing_id: str, cik: str, text: str):
        self.add(filing_id, cik, sentence_keys(text) & self.eval)

    def add(self, filing_id: str, cik: str, shared: set):  # shared eval sentences, found by a worker
        if shared:
            self.by_filing[filing_id] = shared
            for s in shared:
                self.companies.setdefault(s, set()).add(cik)

    def contaminated(self) -> set:
        rare = {s for s, c in self.companies.items() if len(c) <= MAX_LEAK_COMPANIES}
        return {f for f, shared in self.by_filing.items() if shared & rare}


SHARD_TOKENS = 100_000_000  # tokens per output file: 400 MB at 4 bytes each


class ShardWriter:
    """Tokenizes filings and appends them to flat uint32 files {split}_000.bin, {split}_001.bin, ...
    (vocab 128,256 doesn't fit uint16), with <|end_of_text|> after each filing. That marker, not the
    Instruct tokenizer's eos (<|eot_id|> = end of a chat turn), is Llama-3's end-of-document token."""

    def __init__(self, out_dir, split: str, tokenizer):
        import numpy as np
        self.np, self.dir, self.split, self.tok = np, out_dir, split, tokenizer
        self.eod = tokenizer.convert_tokens_to_ids("<|end_of_text|>")
        self.shards, self.file, self.in_shard = [], None, 0

    def encode(self, text: str):
        """Token ids of one filing + the end-of-document id (the part a worker process can do)."""
        return self.np.asarray(self.tok(text, add_special_tokens=False)["input_ids"] + [self.eod], dtype="uint32")

    def write(self, text: str):
        self.write_ids(self.encode(text))

    def write_ids(self, ids):
        if self.file is None or self.in_shard >= SHARD_TOKENS:  # start a new file between filings
            self.close()
            path = self.dir / f"{self.split}_{len(self.shards):03d}.bin"
            self.file, self.in_shard = open(path, "wb"), 0
            self.shards.append({"file": path.name, "tokens": 0})
        ids.tofile(self.file)
        self.in_shard += len(ids)
        self.shards[-1]["tokens"] += len(ids)

    def close(self):
        if self.file:
            self.file.close()
            self.file = None


def iter_filings(year: int, split: str, max_docs: int = None):
    """Yield one filing at a time from {year}/{split}.jsonl as {"id", "cik", "year", "text"}: the
    non-empty sections joined in order. The file is downloaded once (Hugging Face cache) and read
    line by line, so only one filing is in memory at a time."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(REPO, f"{year}/{split}.jsonl", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_docs is not None and i >= max_docs:
                return
            row = json.loads(line)
            parts = [row.get(f"section_{s}") or "" for s in SECTIONS]
            yield {"id": row["filename"], "cik": row["cik"], "year": int(row["year"]),
                   "text": "\n\n".join(p.strip() for p in parts if p.strip())}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2000, 2021)))  # 21 years of 10-Ks
    ap.add_argument("--out-dir", default="training/corpus_prep/data")
    ap.add_argument("--max-docs", type=int, default=None, help="stop after N filings per year/split (for trying it out)")
    ap.add_argument("--workers", type=int, default=__import__("os").cpu_count(),
                    help="processes doing the per-filing work (1 = all in this process)")
    ap.add_argument("--inspect", action="store_true", help="don't build: decode a random window of the shards to read")
    return ap.parse_args()


_EVAL = set()  # each worker process's copy of the eval sentences, set once by _init_worker


def _init_worker(eval_sentences):
    import os
    os.environ["TOKENIZERS_PARALLELISM"] = "false"  # the pool is the parallelism; no extra threads
    global _EVAL
    _EVAL = eval_sentences


TOKENIZER = "meta-llama/Meta-Llama-3-8B"  # base model reads it (same vocabulary as Instruct, tested)
_ENCODER = None  # each worker process's own ShardWriter, used only for its encode()


def _init_encoder():
    import os
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer
    global _ENCODER
    _ENCODER = ShardWriter(None, None, AutoTokenizer.from_pretrained(TOKENIZER))


def encode(d: dict):
    """Pass 2's independent work for one kept filing (runs in a worker): clean + tokenize."""
    return _ENCODER.encode(clean(d["text"]))


def analyze(d: dict) -> dict:
    """Pass 1's independent work for one filing (runs in a worker): clean it, then return small
    notes for the main process, which makes the order-dependent decisions (copies, near-copies)."""
    text = clean(d["text"])
    problem = quality_problem(text)
    if problem:
        return {"id": d["id"], "problem": problem}
    return {"id": d["id"], "cik": d["cik"], "problem": None, "hash": text_hash(text),
            "sig": minhash(text), "shared": sentence_keys(text) & _EVAL}


SPLITS = {"train": "train", "validate": "val"}  # EDGAR split -> our shard name; train first, see pass1


def download(years):
    """Fetch all the year/split files up front, 8 at a time (the passes then read the local cache)."""
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, repo_type="dataset", max_workers=8,
                      allow_patterns=[f"{y}/{s}.jsonl" for y in years for s in SPLITS])


def pass1(args, overlap):
    """Take notes on every filing; return the ids to keep per split and the counts per outcome.
    Train is read before validate with one shared copy/near-copy memory, so a held-out filing that
    copies a training one is dropped (the held-out set must not overlap the training set).
    Workers run analyze() on many filings at once; imap hands back their notes in input order, and
    the copy/near-copy decisions are made here, in that order: same result for any --workers."""
    from collections import Counter
    from multiprocessing import Pool
    seen, index = set(), NearCopyIndex()
    keep, counts = {s: set() for s in SPLITS}, {s: Counter() for s in SPLITS}
    _init_worker(overlap.eval)  # --workers 1: analyze() runs in this process
    pool = Pool(args.workers, _init_worker, (overlap.eval,)) if args.workers > 1 else None
    for split in SPLITS:
        for year in args.years:
            filings = iter_filings(year, split, args.max_docs)
            for n in (pool.imap(analyze, filings, chunksize=4) if pool else map(analyze, filings)):
                why = (n["problem"] or ("exact_copy" if is_exact_copy(n["hash"], seen) else None)
                       or ("near_copy" if index.check_and_add(n["sig"]) else None))
                counts[split][why or "kept"] += 1
                if why is None:
                    keep[split].add(n["id"])
                    overlap.add(n["id"], n["cik"], n["shared"])
    if pool:
        pool.close()
    for split in SPLITS:  # decontamination needs every filing seen first: decided between the passes
        bad = keep[split] & overlap.contaminated()
        keep[split] -= bad
        counts[split]["kept"] -= len(bad)
        counts[split]["contaminated"] = len(bad)
    return keep, counts


def main():
    args = parse_args()
    import time
    from pathlib import Path
    from transformers import AutoTokenizer
    out = Path(args.out_dir)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    if args.inspect:  # read-back check: 300 tokens from a random spot in a random shard
        import numpy as np
        arr = np.fromfile(np.random.choice(sorted(out.glob("*.bin"))), dtype="uint32")
        start = np.random.randint(0, max(len(arr) - 300, 1))
        print(tok.decode(arr[start:start + 300]))
        return
    out.mkdir(parents=True, exist_ok=True)
    evals = Path("training/qlora_financial/data")
    td = time.perf_counter()
    download(args.years)
    t0 = time.perf_counter()
    print(f"download: {t0 - td:.0f} s")
    protected = load_eval_sentences([evals / "val.jsonl", evals / "test.jsonl"])  # our own test questions
    official = load_official_sentences(out / "official")                          # + the official exams'
    print(f"protected sentences: {len(protected):,} own + {len(official):,} official")
    keep, counts = pass1(args, EvalOverlap(protected | official))
    t1 = time.perf_counter()
    print("pass 1:", {s: dict(c) for s, c in counts.items()}, f"{t1 - t0:.0f} s")
    shards = []
    from multiprocessing import Pool
    _init_encoder()  # --workers 1: encode() runs in this process
    pool = Pool(args.workers, _init_encoder) if args.workers > 1 else None
    for split, name in SPLITS.items():  # pass 2: re-read, keep only the survivors, tokenize and write
        writer = ShardWriter(out, name, tok)
        for year in args.years:  # workers tokenize; imap returns in input order, so files are identical
            kept = (d for d in iter_filings(year, split, args.max_docs) if d["id"] in keep[split])
            for ids in (pool.imap(encode, kept, chunksize=2) if pool else map(encode, kept)):
                writer.write_ids(ids)
        writer.close()
        shards += writer.shards
    if pool:
        pool.close()
    t2 = time.perf_counter()
    print("pass 2:", shards, f"{t2 - t1:.0f} s")
    (out / "meta.json").write_text(json.dumps({"tokenizer": tok.name_or_path, "dtype": "uint32",
                                               "end_of_document_id": writer.eod, "shards": shards}, indent=1))
    (out / "stats.json").write_text(json.dumps({"years": args.years, "max_docs": args.max_docs,
                                                "filings": counts, "workers": args.workers,
                                                "download_seconds": round(t0 - td, 1), "pass1_seconds": round(t1 - t0, 1),
                                                "pass2_seconds": round(t2 - t1, 1)}, indent=1))


if __name__ == "__main__":
    main()

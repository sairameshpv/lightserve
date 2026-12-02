"""Normalizes four real, document-grounded financial-QA datasets into
one common chat-format instruction set for QLoRA fine-tuning of
meta-llama/Meta-Llama-3-8B-Instruct, per
~/.claude/plans/floating-squishing-sonnet.md's Design section.

Deliberately local-machine-testable: only needs `datasets` (to pull the
four HF sources) and `transformers` (for the tokenizer, length-audit
only -- no torch/GPU/bitsandbytes required at this stage). Real schema
assumptions below were based on HF dataset-card *descriptions*, not a
live load -- this script's own first real run is what actually confirms
them; every per-source normalizer below fails loudly (asserts on the
raw first example) rather than silently producing wrong text if a field
name doesn't match what the dataset card described.

The four sources, and the one real design decision made per source
(see the plan's Design section for the full reasoning, not repeated
here):
- virattt/financial-qa-10K: plain question/answer/context, used as-is.
- FinGPT/fingpt-convfinqa: already instruction/input/output-formatted;
  its output stays a bare number, not reformatted into a fuller
  sentence (that would mean fabricating text not in the source data).
- FinQA (canonical, with pre_text/post_text/table/question/answers/
  program): the gold program becomes an explicit step-by-step
  calculation section before the final answer -- real CoT signal, not
  discarded. Falls back to plain question->answer for any row whose
  program can't be parsed, rather than emitting wrong reasoning text.
- next-tat/TAT-QA: table + linked paragraphs become the context;
  `derivation` gets the same step-before-answer treatment as FinQA's
  program, for consistency between the two harder-reasoning sources.

Run:
    python3 -m training.qlora_financial.prepare_dataset --out-dir training/qlora_financial/data
"""
import argparse
import ast
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a financial analyst assistant. Answer questions about "
    "company financial documents accurately and concisely, using only "
    "the information given in the context."
)

SEED = 0


def _make_example(user_content: str, assistant_content: str, source: str, group: str) -> dict:
    # group: which source document this example is about -- split() keeps
    # every example sharing a group in the same split (no test leakage).
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "source": source,
        "group": group,
    }


def _text_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def render_table(table) -> str:
    """table: a 2D list (rows of cells). Renders as a plain-text grid --
    not real markdown table syntax, since financial table cells often
    contain '|' and '-' themselves (e.g. date ranges, negative numbers
    in parens) which would corrupt markdown table parsing downstream.
    """
    if not table:
        return ""
    rows = ["\t".join(str(cell) for cell in row) for row in table]
    return "\n".join(rows)


# -- FinQA program DSL -> readable steps ------------------------------
#
# FinQA's program field is a comma-separated sequence of
# `operation(arg1, arg2)` calls, args are either raw numbers, `#N`
# referencing step N's own result (0-indexed), or a `const_N` /
# `const_mN` literal-constant token (`m` prefix = negative, e.g.
# const_m1 = -1) -- confirmed against real loaded rows from
# wandb/finqa-data-processed (every const_ suffix that actually
# appears in the data was enumerated directly: 1,2,3,4,5,6,7,8,9,10,
# 100,1000,100000,1000000,m1 -- all plain digits or the m-negative
# form, no other convention seen). _program_to_steps returns None on
# anything it still can't parse, and the caller falls back to plain
# question->answer for that row rather than emit a wrong reasoning
# chain.
_OP_RE = re.compile(r"(\w+)\(([^)]*)\)")
_CONST_RE = re.compile(r"^const_(m?\d+)$")
_OP_WORDS = {
    "add": "add", "subtract": "subtract", "multiply": "multiply",
    "divide": "divide", "exp": "raise to the power of",
    "greater": "compare (greater than)", "table_max": "take the max of",
    "table_min": "take the min of", "table_sum": "sum",
    "table_average": "average",
}


def _program_to_steps(program: str, results: list = None) -> list:
    if not program:
        return None
    calls = _OP_RE.findall(program)
    if not calls:
        return None
    steps = []
    for i, (op, args_str) in enumerate(calls):
        if op not in _OP_WORDS:
            return None  # unknown operator -- don't guess, fall back
        args = [a.strip() for a in args_str.split(",")]
        resolved = []
        for a in args:
            ref_match = re.match(r"^#(\d+)$", a)
            const_match = _CONST_RE.match(a)
            if ref_match:
                ref = int(ref_match.group(1))
                if ref >= i:
                    return None  # forward/self reference -- malformed
                resolved.append(f"the result of step {ref + 1}")
            elif const_match:
                suffix = const_match.group(1)
                value = -int(suffix[1:]) if suffix.startswith("m") else int(suffix)
                resolved.append(str(value))
            else:
                resolved.append(a)
        steps.append(f"Step {i + 1}: {_OP_WORDS[op]} {' and '.join(resolved)}.")
    return steps


_FORMULA_OPS = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "exp": "**"}


def program_to_formula(program: str):
    """v4: a FinQA / ConvFinQA program as ONE arithmetic formula, for the calculator to compute:
    'subtract(5829, 5735), divide(#0, 5735)' -> '(5829 - 5735) / 5735'. Constants written out,
    '6.625%' -> '(6.625 / 100)'. None for anything else (table_average etc. need a whole row,
    greater() is a yes/no comparison, a bare number is a lookup): those keep the old format."""
    calls = _OP_RE.findall(program or "")
    exprs = []
    for i, (op, args_str) in enumerate(calls):
        if op not in _FORMULA_OPS:
            return None
        parts = []
        for a in (x.strip() for x in args_str.split(",")):
            ref, const = re.fullmatch(r"#(\d+)", a), _CONST_RE.match(a)
            if ref:
                if int(ref[1]) >= i:
                    return None
                parts.append(f"({exprs[int(ref[1])]})")
            elif const:
                parts.append(f"(-{const[1][1:]})" if const[1].startswith("m") else const[1])
            elif re.fullmatch(r"-?\d+(\.\d+)?%", a):
                parts.append(f"({a[:-1]} / 100)")
            elif re.fullmatch(r"-?\d+(\.\d+)?", a):
                parts.append(a)
            else:
                return None
        if len(parts) != 2:
            return None
        exprs.append(f" {_FORMULA_OPS[op]} ".join(parts))
    return exprs[-1] if exprs else None


_NUM_WRITTEN = re.compile(r"\d[\d,]*\.?\d*%?")


def _close(value: float, answer: float, loose: bool) -> bool:
    """The formula gives the dataset's answer, allowing for its rounding (FinQA: 5 decimals;
    TAT-QA, `loose`: 2)."""
    return (abs(round(value, 5) - answer) <= 1.01e-5 or abs(value - answer) <= 1e-3 * abs(answer)
            or (loose and abs(value - answer) <= 0.0051))


def v4_target(calc: str, answer: str, table, text: str = "", derivation: bool = False, rows=None):
    """v4 answer: 'Values:' lines (where each number comes from, locate.values_lines), one
    'Formula:' and the dataset's 'Answer:'. `calc` is a FinQA/ConvFinQA program or, with
    `derivation`, a TAT-QA formula (a percentage answer gets '* 100' written in). None when there
    is no plain formula or it doesn't give the answer: the caller keeps the v3 answer."""
    from training.qlora_financial.calculator import eval_formula
    from training.qlora_financial.locate import values_lines
    answer = str(answer)  # some datasets give the answer as a number
    target = re.search(r"-?\d[\d,]*\.?\d*", answer)
    if not target:
        return None
    a = float(target[0].replace(",", ""))
    if derivation:
        formula = re.sub(r"[,$]", "", calc).strip()
        numbers = [n for n in _NUM_WRITTEN.findall(re.sub(r"[*/]\s*100\b", " ", calc))]
    else:
        formula = program_to_formula(calc)
        numbers = [x.strip() for _, args in _OP_RE.findall(calc or "") for x in args.split(",")
                   if re.fullmatch(r"-?\d+(\.\d+)?%?", x.strip())]
    value = eval_formula(formula) if formula else None
    if value is None:
        return None
    if derivation and not _close(value, a, True) and _close(value * 100, a, True):
        formula, value = f"({formula}) * 100", value * 100
    if not _close(value, a, derivation):
        return None
    lines = values_lines(list(dict.fromkeys(numbers)), table, text, rows)
    return "Values:\n" + "\n".join(lines) + f"\nFormula: {formula}\nAnswer: {answer}"


def _format_answer_with_steps(steps, final_answer) -> str:
    if not steps:
        return str(final_answer)
    return "\n".join(steps) + f"\nAnswer: {final_answer}"


# -- Per-source normalizers --------------------------------------------

def load_financial_qa_10k() -> list:
    from datasets import load_dataset
    ds = load_dataset("virattt/financial-qa-10K", split="train")
    first = ds[0]
    assert {"question", "answer", "context"} <= set(first.keys()), (
        f"financial-qa-10K schema mismatch, got fields: {list(first.keys())}"
    )
    out = []
    for row in ds:
        user = (
            f"Context (from {row.get('ticker', 'a company')}'s "
            f"{row.get('filing', '10-K')} filing):\n{row['context']}\n\n"
            f"Question: {row['question']}"
        )
        out.append(_make_example(user, row["answer"], "financial-qa-10K",
                                 f"10K:{_text_key(row['context'])}"))
    return out


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def load_convfinqa_programs(path: str) -> dict:
    """Original ConvFinQA train_turn.json (github.com/czyssrs/ConvFinQA,
    the same 11,104 turns FinGPT reformatted, minus programs): the turn's
    questions so far -> [(pre_text, cur_program), ...]."""
    programs = {}
    for turn in json.load(open(path)):
        a = turn["annotation"]
        programs.setdefault(tuple(_norm(q) for q in a["cur_dial"]), []).append(
            (_norm(" ".join(turn["pre_text"]))[:200], a["cur_program"],  # + table and text, for v4
             turn["table"], " ".join(turn["pre_text"] + turn["post_text"])))
    return programs


def _convfinqa_match(user: str, programs: dict):
    """This turn in the original file, (pre, program, table, text), matched by its questions (and
    the document text if several conversations ask the same questions); None if no match or the
    candidates disagree. Measured: 11,080 of 11,082 rows match."""
    cands = programs.get(tuple(_norm(q) for q in re.findall(r"^Question: (.*)$", user, flags=re.M)), [])
    cands = [c for c in cands if c[0] in _norm(user)] or cands
    return cands[0] if cands and len({c[1] for c in cands}) == 1 else None


def _convfinqa_program(user: str, programs: dict):
    m = _convfinqa_match(user, programs)
    return m[1] if m else None


def load_convfinqa(programs: dict = None) -> list:
    from datasets import load_dataset
    ds = load_dataset("FinGPT/fingpt-convfinqa", split="train")
    first = ds[0]
    assert {"instruction", "input", "output"} <= set(first.keys()), (
        f"fingpt-convfinqa schema mismatch, got fields: {list(first.keys())}"
    )
    out = []
    for row in ds:
        user = f"{row['instruction']}\n\n{row['input']}"
        # One row per conversation turn; later turns repeat the same
        # document, so the document text (before the Q/A history) is the group.
        doc = row["input"].split("\nQuestion:")[0]
        # Output stays a bare number, as-is -- see module docstring -- unless
        # `programs` is given: then calculation turns get FinQA-style steps.
        m = _convfinqa_match(user, programs) if programs else None
        steps = _program_to_steps(m[1]) if m else None
        out.append(_make_example(user, _format_answer_with_steps(steps, row["output"]), "ConvFinQA",
                                 f"ConvFinQA:{_text_key(doc)}"))
        if m:  # for --format extract: program, answer, table, text, derivation?, known rows
            out[-1]["v4"] = (m[1], row["output"], m[2], m[3], False, None)
    return out


def _finqa_text_field(value) -> str:
    """pre_text/post_text in wandb/finqa-data-processed are stored as
    the *string repr* of a Python list (confirmed via a real loaded
    row: type is str, value looks like "['sentence one .', 'sentence
    two .']"), not an actual list -- ast.literal_eval recovers the
    real list; falls back to the raw string if that ever doesn't hold
    (e.g. a genuinely plain-string row), rather than crash.
    """
    if isinstance(value, list):
        return " ".join(value)
    try:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, list):
            return " ".join(parsed)
    except (ValueError, SyntaxError):
        pass
    return value


def load_finqa(finqa_json: str = None) -> list:
    from datasets import load_dataset
    # dreamerdeo/finqa uses a legacy loading script the current
    # `datasets` library refuses to run at all (confirmed: raises
    # "Dataset scripts are no longer supported"). wandb/finqa-data-
    # processed loads cleanly and keeps the program field the
    # dreamerdeo mirror is missing -- checked live, not assumed.
    ds = load_dataset("wandb/finqa-data-processed", split="train")
    first = ds[0]
    assert {"pre_text", "post_text", "table", "query", "output", "program", "id"} <= set(first.keys()), (
        f"FinQA schema mismatch, got fields: {list(first.keys())}"
    )
    fallback_count = 0
    out = []
    # v4 (--finqa-json, the original FinQA train.json): the table as rows of cells and the gold
    # supporting rows, by id; the prompt keeps this mirror's own rendering
    original = {d["id"]: d for d in json.load(open(finqa_json))} if finqa_json else {}
    for row in ds:
        pre = _finqa_text_field(row["pre_text"])
        post = _finqa_text_field(row["post_text"])
        # table here is already rendered as a plain-text grid by this
        # mirror (confirmed live: "Row 1: ..., Row 2: ..." dash-
        # delimited text, not a list of lists) -- used as-is, not
        # re-rendered through render_table() (which assumes a real
        # list-of-lists and would iterate this string's characters).
        table_text = row["table"]
        user = f"{pre}\n\n{table_text}\n\n{post}\n\nQuestion: {row['query']}"
        answer = row["output"]
        steps = _program_to_steps(row.get("program"))
        if steps is None:
            fallback_count += 1
        target = _format_answer_with_steps(steps, answer)
        # id is "<page>-<question number>", e.g. "ABMD/2015/page_53.pdf-2".
        out.append(_make_example(user, target, "FinQA",
                                 f"FinQA:{row['id'].rsplit('-', 1)[0]}"))
        if (o := original.get(row["id"])) and row.get("program"):
            rows = {int(k.split("_")[1]) for k in o["qa"].get("gold_inds", {}) if k.startswith("table_")}
            out[-1]["v4"] = (row["program"], str(answer), o["table"], f"{pre} {post}", False, rows or None)
    if fallback_count:
        print(f"FinQA: {fallback_count}/{len(out)} rows fell back to plain "
              f"question->answer (program not present or unparseable)")
    return out


def _clean_number(a) -> str:
    """'3.78', not '3.7800000000000002': the TAT-QA copy downloaded in December stores some answers
    with float noise that October's didn't (October's data is reproduced exactly with this)."""
    return str(round(a, 10)) if isinstance(a, float) and len(str(a)) > 12 else str(a)


def load_tatqa() -> list:
    from datasets import load_dataset
    ds = load_dataset("next-tat/TAT-QA", split="train")
    first = ds[0]
    assert {"table", "paragraphs", "questions"} <= set(first.keys()), (
        f"TAT-QA schema mismatch, got fields: {list(first.keys())}"
    )
    out = []
    for context_idx, context_row in enumerate(ds):
        table_text = render_table(context_row["table"].get("table", context_row["table"]))
        paragraphs = {p["order"]: p["text"] for p in context_row["paragraphs"]}
        for q in context_row["questions"]:
            rel = q.get("rel_paragraphs") or []
            rel_text = "\n".join(paragraphs[o] for o in rel if o in paragraphs)
            user = (
                f"Table:\n{table_text}\n\n"
                f"{rel_text}\n\nQuestion: {q['question']}"
            )
            answer = q["answer"]
            if isinstance(answer, list):
                answer = ", ".join(_clean_number(a) for a in answer)
            else:
                answer = _clean_number(answer)
            derivation = q.get("derivation")
            scale = q.get("scale")
            target = answer if not scale or scale == "None" else f"{answer} {scale}"
            step = _tatqa_step(q.get("answer_type"), (derivation or "").strip())
            answer_text = target
            if step:
                target = f"{step}\nAnswer: {target}"
            out.append(_make_example(user, target, "TAT-QA", f"TAT-QA:{context_idx}"))
            if q.get("answer_type") == "arithmetic" and (derivation or "").strip():
                out[-1]["v4"] = (derivation.strip(), answer_text,
                                 context_row["table"].get("table", context_row["table"]), rel_text, True, None)
    return out


_COMPARISON_RE = re.compile(r"^[\s\d.,$%()\-]+([<>]=?[\s\d.,$%()\-]+)+$")


def _tatqa_step(answer_type: str, derivation: str):
    """Only some TAT-QA derivations are reasoning (checked on the real
    train split): arithmetic formulas (5,553), '##'-joined items for count
    questions (305), and pure numeric comparisons like '5,216 > 5,107'
    for span questions (480). The rest (282) are annotator notes such as
    'locate and analyze X in row 4' -- about row numbers the model never
    sees -- so they're dropped (answer only) instead of trained on."""
    if not derivation:
        return None
    if answer_type == "arithmetic":
        return f"Step 1: compute {derivation}."
    if answer_type == "count":
        items = "; ".join(i.strip() for i in derivation.split("##"))
        return f"Step 1: count the matching items: {items}."
    if _COMPARISON_RE.match(derivation):
        return f"Step 1: compare {derivation}."
    return None


# -- Combine, dedup, split, audit ---------------------------------------

def _question_hash(example: dict) -> str:
    q = example["messages"][1]["content"]
    return hashlib.sha256(q.strip().lower().encode()).hexdigest()


def dedup(examples: list) -> list:
    seen = set()
    out = []
    dropped = 0
    for ex in examples:
        h = _question_hash(ex)
        if h in seen:
            dropped += 1
            continue
        seen.add(h)
        out.append(ex)
    if dropped:
        print(f"Dedup: dropped {dropped} near-duplicate examples "
              f"(hash collision on the user-message text)")
    return out


def _long_sentences(text: str) -> set:
    """Fingerprint of a document: its long sentences, normalized to
    lowercase letters and digits only. FinQA and ConvFinQA both store the
    same S&P 500 report text as " . "-separated sentences, just wrapped
    differently -- normalizing makes a shared sentence compare equal.
    Short sentences (< 60 chars) are skipped: boilerplate like "in
    millions" would link unrelated documents together.
    """
    out = set()
    for sentence in re.split(r"\s\.\s|\n", text):
        normalized = re.sub(r"[^a-z0-9]+", "", sentence.lower())
        if len(normalized) >= 60:
            out.add(normalized)
    return out


def link_overlapping_documents(examples: list) -> list:
    """ConvFinQA was built from FinQA's own source reports, so the same
    document shows up in both under different group keys. Any ConvFinQA
    document sharing >= 2 long sentences with a FinQA page gets merged
    into that page's group (union-find, so chains of matches merge too).
    """
    index = {}  # long sentence -> FinQA groups containing it
    for ex in examples:
        if ex["source"] == "FinQA":
            for s in _long_sentences(ex["messages"][1]["content"]):
                index.setdefault(s, set()).add(ex["group"])

    parent = {}

    def find(g):
        while parent.get(g, g) != g:
            g = parent[g]
        return g

    seen, linked = set(), 0
    for ex in examples:
        if ex["source"] != "ConvFinQA" or ex["group"] in seen:
            continue
        seen.add(ex["group"])
        hits = Counter(g for s in _long_sentences(ex["messages"][1]["content"])
                       for g in index.get(s, ()))
        matched = [g for g, n in hits.items() if n >= 2]
        for g in matched:
            parent[find(g)] = find(ex["group"])
        linked += bool(matched)

    for ex in examples:
        ex["group"] = find(ex["group"])
    print(f"Linked {linked}/{len(seen)} ConvFinQA documents to FinQA pages "
          f"from the same report")
    return examples


def split(examples: list, seed: int = SEED) -> tuple:
    # Split by document group, not by example: every question about one
    # document lands in the same split, so test never shares a document
    # (or an earlier ConvFinQA turn's answer) with train.
    rng = random.Random(seed)
    by_group = {}
    for ex in examples:
        by_group.setdefault(ex["group"], []).append(ex)
    groups = sorted(by_group)
    rng.shuffle(groups)
    target = int(len(examples) * 0.05)
    train, val, test = [], [], []
    for g in groups:
        bucket = val if len(val) < target else test if len(test) < target else train
        bucket.extend(by_group[g])
    rng.shuffle(train)  # groups were added whole; mix them for training order
    seen = [{ex["group"] for ex in part} for part in (train, val, test)]
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2]), (
        "a document group landed in more than one split"
    )
    return train, val, test


def audit_lengths(examples: list, tokenizer_name: str, max_seq_len: int) -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    lengths = []
    for ex in examples:
        text = tok.apply_chat_template(ex["messages"], tokenize=False)
        lengths.append(len(tok(text)["input_ids"]))
    lengths.sort()
    n = len(lengths)
    truncated = sum(1 for l in lengths if l > max_seq_len)
    print(f"Token length audit ({n} examples): "
          f"p50={lengths[n // 2]} p90={lengths[int(n * 0.9)]} "
          f"p99={lengths[int(n * 0.99)]} max={lengths[-1]}")
    print(f"At max_seq_len={max_seq_len}: {truncated}/{n} "
          f"({100 * truncated / n:.1f}%) examples would be truncated")


def write_jsonl(examples: list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="training/qlora_financial/data")
    ap.add_argument("--tokenizer", default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--convfinqa-steps", metavar="TRAIN_TURN_JSON",
                    help="original ConvFinQA train_turn.json: give calculation turns Step lines (default: bare numbers)")
    ap.add_argument("--format", choices=["v3", "extract"], default="v3",
                    help="extract (v4): calculation answers as Values (with their table row/column) -> "
                         "Formula -> Answer; same questions and split as v3")
    ap.add_argument("--finqa-json", help="original FinQA train.json (github.com/czyssrs/FinQA), for --format extract")
    args = ap.parse_args()
    programs = load_convfinqa_programs(args.convfinqa_steps) if args.convfinqa_steps else None

    loaders = {
        "financial-qa-10K": load_financial_qa_10k,
        "ConvFinQA": lambda: load_convfinqa(programs),
        "FinQA": lambda: load_finqa(args.finqa_json if args.format == "extract" else None),
        "TAT-QA": load_tatqa,
    }
    all_examples = []
    for name, loader in loaders.items():
        rows = loader()
        print(f"{name}: {len(rows)} examples")
        all_examples.extend(rows)
    print(f"Combined: {len(all_examples)} examples before dedup")

    all_examples = dedup(all_examples)
    print(f"Combined: {len(all_examples)} examples after dedup")
    all_examples = link_overlapping_documents(all_examples)

    train, val, test = split(all_examples, seed=args.seed)
    print(f"Split: train={len(train)} val={len(val)} test={len(test)}")
    v4 = Counter()
    for ex in all_examples:  # after the split, so the split can't depend on the answer format
        info = ex.pop("v4", None)
        if args.format == "extract" and info:
            calc, answer, table, text, derivation, rows = info
            new = v4_target(calc, answer, table, text, derivation, rows)
            v4[ex["source"], "v4" if new else "kept v3"] += 1
            if new:
                ex["messages"][2]["content"] = new
                v4[ex["source"], "every value located"] += all(" = " in l for l in new.split("\n") if l.startswith("- "))
    if v4:
        print("v4 answers:", dict(sorted(v4.items())))

    audit_lengths(all_examples, args.tokenizer, args.max_seq_len)

    out_dir = Path(args.out_dir)
    write_jsonl(train, out_dir / "train.jsonl")
    write_jsonl(val, out_dir / "val.jsonl")
    write_jsonl(test, out_dir / "test.jsonl")
    print(f"Wrote train/val/test JSONL to {out_dir}")


if __name__ == "__main__":
    main()

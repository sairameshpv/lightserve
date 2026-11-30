import json
import os
from pathlib import Path

import huggingface_hub
import pytest

import random

import numpy as np

from training.corpus_prep import prepare_corpus
from training.corpus_prep.prepare_corpus import (EvalOverlap, NearCopyIndex, ShardWriter, clean, is_exact_copy,
                                                 iter_filings, minhash, quality_problem, sentence_keys)


class CharTokenizer:  # stand-in for Llama-3's: one token per character, no download needed
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def convert_tokens_to_ids(self, token):
        return 200_000  # above 65,535: only survives if the files really are 32-bit


def test_pass1_same_decisions_with_one_or_two_workers(monkeypatch):
    from types import SimpleNamespace
    base = " ".join(_words(3000, seed=1))
    docs = {"train": [{"id": "a", "cik": "A", "year": 2018, "text": base},
                      {"id": "b", "cik": "B", "year": 2018, "text": base},                           # exact copy
                      {"id": "c", "cik": "C", "year": 2018, "text": " ".join(_edit(base.split(), 0.01, 3))},
                      {"id": "d", "cik": "D", "year": 2018, "text": "Item 1. Business"},             # junk
                      {"id": "e", "cik": "E", "year": 2018, "text": " ".join(_words(3000, 5)) + "\n" + LEAK}],
            "validate": [{"id": "f", "cik": "F", "year": 2018, "text": " ".join(_words(3000, 6))}]}
    monkeypatch.setattr(prepare_corpus, "iter_filings", lambda year, split, max_docs=None: iter(docs[split]))
    results = [prepare_corpus.pass1(SimpleNamespace(years=[2018], max_docs=None, workers=w),
                                    EvalOverlap(sentence_keys(LEAK))) for w in (1, 2)]
    assert results[0] == results[1]
    keep, counts = results[0]
    assert keep == {"train": {"a"}, "validate": {"f"}}
    assert dict(counts["train"]) == {"kept": 1, "exact_copy": 1, "near_copy": 1, "too_few_words": 1, "contaminated": 1}


def test_shard_writer_round_trip_and_new_file_between_filings(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_corpus, "SHARD_TOKENS", 5)  # tiny files, to see the split
    w = ShardWriter(tmp_path, "train", CharTokenizer())
    for text in ("abc", "defgh", "ij"):
        w.write(text)
    w.close()
    files = [np.fromfile(tmp_path / s["file"], dtype="uint32").tolist() for s in w.shards]
    eod = 200_000
    assert files == [[97, 98, 99, eod, 100, 101, 102, 103, 104, eod], [105, 106, eod]]  # never split mid-filing
    assert [s["tokens"] for s in w.shards] == [(tmp_path / s["file"]).stat().st_size // 4 for s in w.shards]

LEAK = "In 2018 we received commitments for $30.0 billion in debt financing to fund the merger."
BOILER = "Property, plant and equipment are stated at cost less accumulated depreciation and amortization."


def test_sentence_keys_match_across_spacing_and_skip_short_ones():
    finqa_style = "in 2018 we received commitments for $ 30.0 billion in debt financing to fund the merger . see note 5 ."
    assert sentence_keys(finqa_style) == sentence_keys(LEAK)  # "see note 5" is too short to count
    assert len(sentence_keys(finqa_style)) == 1


def test_eval_overlap_flags_rare_sentences_not_boilerplate():
    overlap = EvalOverlap(sentence_keys(LEAK) | sentence_keys(BOILER))
    overlap.note("a_2018", "A", f"Overview.\n{LEAK}\n{BOILER}")   # the leak's source company...
    overlap.note("a_2019", "A", f"{LEAK}")                        # ...repeating it in later years: 3 filings,
    overlap.note("a_2020", "A", f"{LEAK}")                        # but 1 company, so still rare (still a leak)
    for cik in "BCD":                                             # boilerplate in 3 more companies
        overlap.note(f"{cik.lower()}_2018", cik, f"Revenue grew.\n{BOILER}")
    assert overlap.contaminated() == {"a_2018", "a_2019", "a_2020"}


def _words(n, seed):
    rng = random.Random(seed)
    return [f"w{rng.randrange(5000)}" for _ in range(n)]


def _edit(words, share, seed):  # replace a share of the words, like changed numbers and names
    rng = random.Random(seed)
    return [f"new{rng.randrange(10**6)}" if rng.random() < share else w for w in words]


def _jaccard(a, b):  # true similarity of the 5-word shingle sets
    sa, sb = ({tuple(x[i:i + 5]) for i in range(len(x) - 4)} for x in (a, b))
    return len(sa & sb) / len(sa | sb)


def test_minhash_estimates_true_similarity():
    base = _words(3000, seed=1)
    for share in (0.01, 0.03, 0.1):
        other = _edit(base, share, seed=2)
        estimate = float((minhash(" ".join(base)) == minhash(" ".join(other))).mean())
        assert abs(estimate - _jaccard(base, other)) < 0.1  # 128 values: typical error ~0.03-0.04


def test_near_copy_index_catches_light_edits_only():
    base = _words(3000, seed=1)
    index = NearCopyIndex()
    assert index.check_and_add(minhash(" ".join(base))) is None                    # first: kept
    assert index.check_and_add(minhash(" ".join(_edit(base, 0.01, 3))))[0] == 0    # 1% of words changed (~93% similar): near-copy of #0
    assert index.check_and_add(minhash(" ".join(_words(3000, seed=4)))) is None    # unrelated: kept

REPORT = "\n".join(f"In {2000 + i} revenue in segment {i} grew because demand was strong." for i in range(60))


def test_quality_passes_a_normal_report_even_with_page_headers():
    # Like real 10-Ks: a "•" on its own line before each point, a header once per 10 points ("page").
    # About half the lines are repeats (the old per-line rule failed it), but only ~7% of the characters.
    lines = [f"•\n{ln}" for ln in REPORT.split("\n")]
    with_headers = "\n".join("Notes to Consolidated Financial Statements\n" + "\n".join(lines[i:i + 10])
                             for i in range(0, len(lines), 10))
    assert quality_problem(REPORT) is None
    assert quality_problem(with_headers) is None  # short repeated headers: the fix from stage B


def test_quality_rejects_each_kind_of_junk():
    paragraph = " ".join(f"The company recorded item {i} under the standard." for i in range(20))
    assert quality_problem("Item 1. Business") == "too_few_words"
    assert quality_problem("x " * 300) == "odd_word_length"
    assert quality_problem(" ".join(str(1000 + i) for i in range(300))) == "few_alpha_words"
    assert quality_problem("\n".join([paragraph] * 4)) == "repeated_lines"  # pasted 4 times


def test_exact_copy_caught_only_for_identical_text():
    seen = set()
    assert [is_exact_copy(t, seen) for t in (REPORT, REPORT + ".", REPORT)] == [False, False, True]


def test_clean_drops_page_numbers_but_keeps_years():
    text = "Item 1. Business\n12\n- 13 -\nPage 14\nF-3\nTable of Contents\nRevenue grew.\n2019"
    assert clean(text) == "Item 1. Business\nRevenue grew.\n2019"


def test_clean_fixes_odd_spaces_ligatures_and_blank_lines():
    assert clean("The ﬁrm   earned\n\n\n\nmore.") == "The firm earned\n\nmore."


def test_iter_filings_joins_nonempty_sections_in_order(tmp_path, monkeypatch):
    rows = [{"filename": "1_2019.htm", "cik": "1", "year": "2019",
             "section_7": "Item 7. MD&A", "section_1": "Item 1. Business ", "section_1A": "  "},
            {"filename": "2_2019.htm", "cik": "2", "year": "2019", "section_1": "x"}]
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: str(path))  # no network
    docs = list(iter_filings(2019, "train", max_docs=1))
    assert docs == [{"id": "1_2019.htm", "cik": "1", "year": 2019, "text": "Item 1. Business\n\nItem 7. MD&A"}]


@pytest.mark.skipif(not (os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").exists()),
                    reason="needs a Hugging Face token: the Llama-3 tokenizers are gated (CI has none)")
def test_base_tokenizer_is_used_and_cuts_text_exactly_like_instruct():
    # The library is read by BASE Llama-3-8B, so it must be cut by base's tokenizer. Base and Instruct
    # share one vocabulary; this proves it on 10-K-like text (numbers, $, %, tables), so the October
    # files cut by Instruct's tokenizer stay valid too. Downloads ~9 MB of tokenizer files (gated: HF token).
    from transformers import AutoTokenizer
    assert prepare_corpus.TOKENIZER == "meta-llama/Meta-Llama-3-8B"
    base = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")
    instruct = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")
    text = ("ITEM 7. Net revenue rose 12.4% to $1,234.5 million in fiscal 2019 (2018: $1,098.2).\n"
            "| Segment | 2019 | 2018 |\n|---|---|---|\n| Cloud | 456 | 389 |  Café — “risk”")
    assert base(text, add_special_tokens=False)["input_ids"] == instruct(text, add_special_tokens=False)["input_ids"]
    assert base.convert_tokens_to_ids("<|end_of_text|>") == instruct.convert_tokens_to_ids("<|end_of_text|>") == 128001


def test_official_test_sets_are_protected_too():
    # The official exams (FinQA test, ConvFinQA dev, TAT-QA test) come from reports of 1999-2019, inside
    # the 2000-2020 library: a filing that holds one of their sentences must be dropped, like our own tests.
    finqa = [{"pre_text": ["overview .", LEAK], "post_text": ["( in millions )"], "table": [["a", "1"]]}]
    tatqa = [{"paragraphs": [{"uid": "p1", "order": 1, "text": BOILER}], "table": {}, "questions": []}]
    texts = list(prepare_corpus.official_report_texts(finqa, "finqa")) + \
        list(prepare_corpus.official_report_texts(tatqa, "tatqa"))
    assert texts == [f"overview .\n{LEAK}\n( in millions )", BOILER]
    overlap = EvalOverlap(set().union(*(sentence_keys(t) for t in texts)))
    overlap.note("x_2018", "X", f"Intro.\n{LEAK}")
    overlap.note("y_2018", "Y", "Nothing shared here at all, just an ordinary long sentence about revenue.")
    assert overlap.contaminated() == {"x_2018"}


def test_default_years_are_2000_to_2020(monkeypatch):
    monkeypatch.setattr("sys.argv", ["prepare_corpus"])
    assert prepare_corpus.parse_args().years == list(range(2000, 2021))  # 21 years, as the grant run reads

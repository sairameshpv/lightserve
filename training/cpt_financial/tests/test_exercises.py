import numpy as np

from training.cpt_financial.exercises import (numbers_in, parse, pick_passages, render, verify,
                                              write_bin)

PASSAGE = ("Rental expense was approximately $13,894 in 2002, $12,355 in 2001 and $12,695 in 2000. "
           "Severance costs of $7.4 million covered 42 employees at the Austin facility.")


def test_numbers_in_reads_money_commas_and_decimals():
    assert {13894.0, 12355.0, 12695.0, 7.4, 42.0, 2002.0} <= numbers_in(PASSAGE)


def test_parse_splits_exercises_and_ignores_chatter():
    raw = ("Here are the exercises:\n\nQ: How much did rental expense change from 2001 to 2002?\n"
           "A: Step 1: subtract 13,894 and 12,355.\nAnswer: 1539\n\n"
           "Q: Where was the facility?\nA: Answer: the Austin facility\n")
    exs = parse(raw)
    assert [e["q"] for e in exs] == ["How much did rental expense change from 2001 to 2002?",
                                     "Where was the facility?"]
    assert exs[0]["a"] == "Step 1: subtract 13,894 and 12,355.\nAnswer: 1539"
    assert exs[1]["a"] == "Answer: the Austin facility"


def test_verify_keeps_right_arithmetic_on_the_passages_numbers():
    ok = {"q": "Change 2001 to 2002?", "a": "Step 1: subtract 13,894 and 12,355.\nAnswer: 1539"}
    two = {"q": "Average?", "a": "Step 1: add 13,894 and 12,355.\nStep 2: divide the result of step 1 and 2.\n"
                                 "Answer: 13124.5"}
    assert verify(PASSAGE, ok) and verify(PASSAGE, two)


def test_verify_drops_wrong_arithmetic():
    assert not verify(PASSAGE, {"q": "?", "a": "Step 1: subtract 13,894 and 12,355.\nAnswer: 1600"})


def test_verify_drops_a_number_that_is_not_in_the_passage():
    assert not verify(PASSAGE, {"q": "?", "a": "Step 1: subtract 13,894 and 10,000.\nAnswer: 3894"})


def test_verify_text_answers_must_be_copied_from_the_passage():
    assert verify(PASSAGE, {"q": "Where?", "a": "Answer: the Austin facility"})
    assert not verify(PASSAGE, {"q": "Where?", "a": "Answer: the Dallas plant"})
    assert not verify(PASSAGE, {"q": "Where?", "a": "Answer: " + PASSAGE})  # whole passage isn't an answer


def test_render_puts_the_exercises_after_the_passage():
    text = render(PASSAGE, [{"q": "Where?", "a": "Answer: the Austin facility"}])
    assert text.startswith(PASSAGE) and text.endswith("Q: Where?\nA: Answer: the Austin facility")
    assert "Questions about this passage" in text


class FakeTok:
    """Characters as token ids; 0 stands for the end-of-document marker."""
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def test_write_bin_round_trips_with_end_markers(tmp_path):
    n = write_bin(["ab", "cde"], FakeTok(), tmp_path / "train_000.bin")
    ids = np.fromfile(tmp_path / "train_000.bin", dtype=np.uint32).tolist()
    assert ids == [97, 98, 0, 99, 100, 101, 0] and n == 7


def test_pick_passages_skips_document_boundaries_and_number_poor_text(tmp_path):
    rich = "Sales were 10, 20, 30, 40, 50 and 60 dollars. " * 4
    poor = "No figures here at all, just words and more words. " * 4
    ids = FakeTok().encode(rich) + [0] + FakeTok().encode(poor)
    np.array(ids, dtype=np.uint32).tofile(tmp_path / "train_000.bin")
    got = pick_passages([tmp_path / "train_000.bin"], FakeTok(), n=5, length=40, seed=0, min_numbers=6)
    assert got and all("\x00" not in p and len(numbers_in(p)) >= 6 for p in got)
    assert all("No figures" not in p for p in got)


def test_amounts_in_leaves_out_years():
    from training.cpt_financial.exercises import amounts_in
    assert amounts_in(PASSAGE) == {13894.0, 12355.0, 12695.0, 7.4, 42.0}


def test_parse_accepts_a_text_answer_without_the_answer_label():
    assert parse("Q: Which company?\nA: Imagitas\n") == [{"q": "Which company?", "a": "Answer: Imagitas"}]


def test_verify_drops_arithmetic_on_years_only():
    assert not verify(PASSAGE, {"q": "?", "a": "Step 1: subtract 2002 and 2001.\nAnswer: 1"})


def test_verify_accepts_a_one_word_copied_name():
    assert verify(PASSAGE, {"q": "Where?", "a": "Answer: Austin"})


def test_parse_turns_a_no_calculation_answer_into_a_lookup():
    raw = ("Q: Rental expense in 2001?\nA: Step 1: None\nAnswer: 12,355\n\n"
           "Q: Severance?\nA: No calculation needed, the value is given directly. | Answer: 7.4\n")
    assert [e["a"] for e in parse(raw)] == ["Answer: 12,355", "Answer: 7.4"]


def test_verify_lookups_need_the_number_in_the_passage():
    assert verify(PASSAGE, {"q": "Rental expense in 2001?", "a": "Answer: 12355"})
    assert not verify(PASSAGE, {"q": "?", "a": "Answer: 99,999"})
    assert not verify(PASSAGE, {"q": "Year?", "a": "Answer: 2002"})  # a year alone isn't an exercise


def test_verify_allows_a_final_full_stop_on_a_copied_phrase():
    assert verify(PASSAGE, {"q": "Where?", "a": "Answer: the Austin facility."})


def test_parse_tidies_steps_into_the_calculators_form():
    raw = ("Q: Change?\nA: Step 1: subtract $13,894 million and $12,355 million.\nStep 2: None needed.\n"
           "Answer: 1539\n\nQ: Share?\nA: Step 1: divide 7.4 by 42.\nAnswer: 0.17619\n\n"
           "Q: Part?\nA: Step 1: multiply 13,894 and 90 percent.\nAnswer: 12504.6\n")
    assert [e["a"] for e in parse(raw)] == [
        "Step 1: subtract 13,894 and 12,355.\nAnswer: 1539",
        "Step 1: divide 7.4 and 42.\nAnswer: 0.17619",
        "Step 1: multiply 13,894 and 90%.\nAnswer: 12504.6"]
    assert all(verify(PASSAGE, e) for e in parse(raw)[:2])

import pytest

from training.qlora_financial.paper_grader import finqa_execution, split_prediction


def test_finqa_execution_is_the_result_rounded_to_5_decimals_equal_to_the_gold():
    steps = "Step 1: subtract 5829 and 5735.\nStep 2: divide the result of step 1 and 5735.\nAnswer: 0.0165"
    assert finqa_execution(steps, "0.01639")                       # the steps, recomputed: 0.016390...
    assert not finqa_execution(steps, "0.01639", calculator=False)   # its own written number: 0.0165
    assert finqa_execution("Answer: 0.01639", "0.01639", calculator=False)
    assert not finqa_execution("Answer: 0.0164", "0.01639", calculator=False)  # exact after rounding, no 1%
    assert finqa_execution("Answer: yes", "yes") and not finqa_execution("Answer: no", "yes")


def test_a_prediction_is_split_into_answer_and_scale_like_tatqa_expects():
    assert split_prediction("Step 1: compute 5 - 3.\nAnswer: 2 million") == ("2", "million")
    assert split_prediction("Answer: 15.7 percent") == ("15.7", "percent")
    assert split_prediction("12.5%") == ("12.5", "percent")
    assert split_prediction("2019, 2018") == (["2019", "2018"], "")       # several spans
    assert split_prediction("The two-class method") == ("The two-class method", "")
    assert split_prediction("Answer: 1,234 thousand") == ("1,234", "thousand")  # no split inside a number


def test_tatqa_official_scorer_gives_partial_credit_for_text():
    pytest.importorskip("scipy")
    from training.qlora_financial.paper_grader import tatqa_em_f1
    gold = {"answer": ["two-class method"], "answer_type": "span", "scale": ""}
    try:
        em, f1 = tatqa_em_f1("The two-class method", gold)
    except OSError:
        pytest.skip("official TAT-QA scorer not downloadable here")
    assert em == 1.0 and f1 == 1.0                 # articles and case don't count (DROP-style)
    em, f1 = tatqa_em_f1("2019, 2018", {"answer": ["2018", "2019"], "answer_type": "multi-span", "scale": ""})
    assert em == 1.0                               # order of spans doesn't count


def test_rescore_can_score_the_voted_answer_instead():
    from training.qlora_financial.paper_grader import rescore
    rows = [{"source": "FinQA", "gold": "20", "answer": "Answer: 220", "vote": "Answer: 20"}]
    assert rescore(rows, {})["FinQA"]["exec"] == 0.0
    assert rescore(rows, {}, key="vote")["FinQA"]["exec"] == 100.0

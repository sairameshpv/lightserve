from training.qlora_financial.error_analysis import classify, gold_numbers


def test_gold_numbers_come_from_the_program_or_derivation_without_constants():
    assert gold_numbers("subtract(5829, 5735), divide(#0, 5735)") == {5829.0, 5735.0}
    assert gold_numbers("multiply(450, const_1000000), multiply(#0, 6.625%)") == {450.0, 6.625}
    assert gold_numbers("(152,231 - 109,283)/109,283 * 100") == {152231.0, 109283.0}  # TAT-QA: 100 = percent


def test_each_kind_of_wrong_answer():
    prog = "subtract(5829, 5735), divide(#0, 5735)"
    # a number that isn't one of the gold program's numbers
    assert classify("Step 1: subtract 5829 and 5000.\nAnswer: 829", "0.01639", gold_numbers(prog)) == "wrong numbers"
    # the right numbers, combined the wrong way (a change instead of a % change)
    assert classify("Step 1: subtract 5829 and 5735.\nAnswer: 94", "0.01639", gold_numbers(prog)) == "right numbers, wrong method"
    # off by a power of ten: forgot to turn millions into units
    units = gold_numbers("multiply(450, const_1000000), multiply(#0, 6.625%)")
    assert classify("Step 1: multiply 450 and 6.625%.\nAnswer: 29.8125", "29812500.0", units) == "units or scale"
    # a bare number where a calculation was needed
    assert classify("36.2", "35.8", gold_numbers("subtract(60.94, 25.14)")) == "no working shown"
    # nothing to calculate: the gold answer is a lookup or a text span
    assert classify("the modified method", "the retrospective method", set()) == "not a calculation"


def test_v4_answers_are_sorted_from_their_formula():
    prog = "subtract(5829, 5735), divide(#0, 5735)"
    wrong = "Values:\n- a, 2019 = 5829\n- a, 2017 = 5100\nFormula: (5829 - 5100) / 5100\nAnswer: 0.1429"
    assert classify(wrong, "0.01639", gold_numbers(prog)) == "wrong numbers"
    method = "Values:\n- a, 2019 = 5,829\n- a, 2018 = 5,735\nFormula: 5829 - 5735\nAnswer: 94"
    assert classify(method, "0.01639", gold_numbers(prog)) == "right numbers, wrong method"

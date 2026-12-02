from training.qlora_financial.prepare_dataset import program_to_formula


def test_a_program_becomes_one_formula():
    assert program_to_formula("subtract(5829, 5735)") == "5829 - 5735"
    assert program_to_formula("subtract(5829, 5735), divide(#0, 5735)") == "(5829 - 5735) / 5735"
    # constants written out, percentages as / 100, a later step using two earlier ones
    assert program_to_formula("multiply(450, const_1000000), multiply(#0, 6.625%)") == "(450 * 1000000) * (6.625 / 100)"
    assert program_to_formula("add(1, 2), add(3, 4), divide(#0, #1)") == "(1 + 2) / (3 + 4)"
    assert program_to_formula("multiply(#0, const_m1)") is None          # refers to a step that isn't there
    assert program_to_formula("add(5, const_m1)") == "5 + (-1)"


def test_programs_without_plain_arithmetic_keep_the_old_format():
    assert program_to_formula("table_average(net sales, none)") is None   # needs the whole row
    assert program_to_formula("greater(5, 3)") is None                    # a yes/no comparison
    assert program_to_formula("") is None and program_to_formula("60.94") is None  # a lookup, no calculation


TABLE = [["", "2019", "2018"], ["net sales", "$ 1,276", "$ 1,250"]]


def test_a_v4_answer_lists_the_values_then_one_formula_then_the_answer():
    from training.qlora_financial.prepare_dataset import v4_target
    assert v4_target("subtract(1276, 1250), divide(#0, 1250)", "0.0208", TABLE) == (
        "Values:\n- net sales, 2019 = 1276\n- net sales, 2018 = 1250\n"
        "Formula: (1276 - 1250) / 1250\nAnswer: 0.0208")
    # TAT-QA: its own formula; a percentage answer gets the x 100 written into the formula
    assert v4_target("(1,276 - 1,250)/1,250", "2.08 percent", TABLE, derivation=True) == (
        "Values:\n- net sales, 2019 = 1,276\n- net sales, 2018 = 1,250\n"
        "Formula: ((1276 - 1250)/1250) * 100\nAnswer: 2.08 percent")


def test_no_v4_answer_when_the_formula_does_not_give_the_answer():
    from training.qlora_financial.prepare_dataset import v4_target
    assert v4_target("subtract(1276, 1250)", "99", TABLE) is None
    assert v4_target("table_average(net sales, none)", "1263", TABLE) is None

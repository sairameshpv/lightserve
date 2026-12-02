from training.qlora_financial.official_eval import build_convfinqa, build_finqa, build_tatqa, grade

DOC = {"pre_text": ["revenue rose ."], "post_text": ["see note 5 ."],
       "table": [["", "2019", "2018"], ["revenue", "$ 120", "$ 100"]]}


def test_convfinqa_turns_carry_the_history_like_training():
    d = {**DOC, "id": "X/2019/page_1.pdf",
         "annotation": {"dialogue_break": ["what was revenue in 2019?", "and the change from 2018?"],
                        "exe_ans_list": [120.0, 20.0]}}
    qs = build_convfinqa([d])
    assert [q["gold"] for q in qs] == ["120.0", "20.0"]
    user = qs[1]["messages"][1]["content"]
    assert "<table class='wikitable'><tr><td>1</td><td>-</td><td>2019</td>" in user  # empty cell -> "-"
    assert user.endswith("\nQuestion: what was revenue in 2019?\nAnswer: 120.0\nQuestion: and the change from 2018?\n")


def test_finqa_prompt_uses_the_pipe_table_and_exe_ans_as_gold():
    d = {**DOC, "id": "X/2019/page_1.pdf-0", "qa": {"question": "what is the change?", "exe_ans": 20.0}}
    q = build_finqa([d])[0]
    assert q["messages"][1]["content"] == ("revenue rose .\n\n | 2019 | 2018\nrevenue | $ 120 | $ 100\n\n"
                                           "see note 5 .\n\nQuestion: what is the change?")
    assert q["gold"] == "20.0" and q["messages"][0]["role"] == "system"


def test_tatqa_uses_related_paragraphs_and_adds_the_scale_word():
    d = {"table": {"table": [["", "2019"], ["Sales", "5"]]},
         "paragraphs": [{"order": 1, "text": "Intro."}, {"order": 2, "text": "Sales grew."}],
         "questions": [{"uid": "u1", "question": "What were sales?", "answer": 5, "scale": "million",
                        "rel_paragraphs": ["2"], "answer_type": "span"}]}
    q = build_tatqa([d])[0]
    assert q["messages"][1]["content"] == "Table:\n\t2019\nSales\t5\n\nSales grew.\n\nQuestion: What were sales?"
    assert q["gold"] == "5 million"


def test_grade_numbers_with_and_without_the_calculator_and_text_answers():
    g = grade("Step 1: subtract 120 and 100.\nAnswer: 21", "20.0")
    assert g == {"numeric": True, "official": False, "fair": False, "fair_calc": True}  # steps say 20
    assert grade("Answer: 20.1", "20.0")["official"] and not grade("Answer: 20.1", "20.0")["fair"]
    t = grade("the modified retrospective method.", "the modified retrospective method")
    assert t["numeric"] is False and t["official"] and t["fair"] and t["fair_calc"]


def test_summary_reports_a_clean_score_without_questions_seen_in_training():
    from training.qlora_financial.official_eval import summarize
    rows = [{"source": "FinQA", "numeric": True, "seen": s, "official": ok, "fair": ok, "fair_calc": ok}
            for s, ok in [(True, True), (False, True), (False, False)]]
    r = summarize(rows)["FinQA"]
    assert (r["n"], r["seen_in_training"], r["official"], r["clean_official"]) == (3, 1, 66.7, 50.0)


def test_summary_survives_failed_requests_and_an_all_seen_set():
    from training.qlora_financial.official_eval import summarize
    rows = [{"source": "TAT-QA", "numeric": True, "seen": True, "official": True, "fair": True, "fair_calc": True},
            {"source": "TAT-QA", "error": "HTTP 500"}]                       # a request that failed 3 times
    r = summarize(rows)["TAT-QA"]
    assert (r["n"], r["errors"], r["official"], r["clean_official"]) == (1, 1, 100.0, None)


def test_grade_uses_the_v4_formula_with_the_calculator():
    v4 = "Values:\n- sales, 2014 = 8.5\n- sales, 2013 = 52.3\nFormula: (8.5 - 52.3) / 52.3\nAnswer: -0.9"
    g = grade(v4, "-0.83748")
    assert g == {"numeric": True, "official": False, "fair": False, "fair_calc": True}  # the formula is right

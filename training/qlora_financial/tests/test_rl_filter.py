from training.qlora_financial.rl_filter import pick_mixed

LABEL = "Step 1: subtract 120 and 100.\nAnswer: 20"


def _row(q):
    return {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": q},
                         {"role": "assistant", "content": LABEL}], "source": "FinQA", "group": q}


def test_only_questions_with_both_right_and_wrong_answers_are_kept():
    answers = {"easy": ["Answer: 20"] * 8,                       # all right: nothing to learn
               "hard": ["Answer: 5"] * 8,                        # all wrong: nothing to learn
               "mixed": ["Answer: 20"] * 3 + ["Answer: 5"] * 5}  # GRPO learns from these
    kept, stats = pick_mixed([_row(q) for q in answers], lambda messages: answers[messages[1]["content"]])
    assert [r["group"] for r in kept] == ["mixed"]
    assert stats == {"all_right": 1, "all_wrong": 1, "mixed": 1}


def test_the_model_sees_only_system_and_question_not_the_answer():
    seen = []
    pick_mixed([_row("q")], lambda messages: seen.append(messages) or ["Answer: 20"])
    assert [m["role"] for m in seen[0]] == ["system", "user"]

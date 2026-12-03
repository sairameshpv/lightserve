from training.qlora_financial.grpo import reward, rl_score

LABEL = "Step 1: subtract 120 and 100.\nAnswer: 20"


def test_reward_is_the_fair_checker_after_the_calculator():
    assert rl_score("Step 1: subtract 120 and 100.\nAnswer: 21", LABEL) == 1.0   # slip fixed by the calculator
    assert rl_score("Step 1: add 120 and 100.\nAnswer: 220", LABEL) == 0.0
    assert rl_score("Formula: 120 - 100\nAnswer: 20", LABEL) == 1.0              # v4 layout too
    assert rl_score("$83.0", "$83.0") == 1.0                                     # a bare lookup answer


def test_working_cut_off_before_the_answer_scores_zero():
    assert rl_score("Step 1: subtract 120 and 20.", LABEL) == 0.0    # its own step number isn't an answer
    assert rl_score("Formula: 120 - 100", LABEL) == 0.0


def test_trl_reward_reads_chat_completions_and_the_label_column():
    done = [[{"role": "assistant", "content": "Answer: 20"}], [{"role": "assistant", "content": "Answer: 5"}]]
    assert reward(prompts=None, completions=done, label=[LABEL, LABEL]) == [1.0, 0.0]
    assert reward(prompts=None, completions=["Answer: 20"], label=[LABEL]) == [1.0]  # plain-text completions

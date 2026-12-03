import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from training.qlora_financial.teacher_logprobs import example_key, split_answer, teacher_topk


class FakeTok:
    """Like Llama's layout with ints for tokens: an answer is 99 (assistant header) + content + 98 (end
    marker); add_generation_prompt appends the header alone."""

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True, **kw):
        ids = [t for m in messages for t in ([99, *m["content"], 98] if m["role"] == "assistant" else m["content"])]
        return ids + [99] if add_generation_prompt else ids


def test_the_answer_is_what_follows_the_prompt_in_the_full_conversation():
    prompt = [{"role": "system", "content": [1, 2]}, {"role": "user", "content": [3]}]
    full, answer = split_answer(FakeTok(), prompt, [{"role": "assistant", "content": [7, 8]}])
    assert full == [1, 2, 3, 99, 7, 8, 98] and answer == [7, 8, 98]   # the end marker is learned too


class DictTok(FakeTok):
    """transformers 5: apply_chat_template(tokenize=True) returns {input_ids, attention_mask}."""

    def apply_chat_template(self, messages, **kw):
        ids = super().apply_chat_template(messages, **kw)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_the_split_works_when_the_tokenizer_returns_a_dict():
    prompt = [{"role": "system", "content": [1, 2]}, {"role": "user", "content": [3]}]
    assert split_answer(DictTok(), prompt, [{"role": "assistant", "content": [7, 8]}])[1] == [7, 8, 98]


def test_teacher_topk_equals_the_full_softmax_at_the_answer_positions():
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=4)
    model = transformers.LlamaForCausalLM(cfg).eval()
    prompt, answer = [5, 6, 7, 8], [9, 10, 11]
    ids, lp = teacher_topk(model, prompt, answer, k=5)
    with torch.no_grad():
        full = torch.log_softmax(model(torch.tensor([prompt + answer])).logits[0].float(), -1)
    want = full[len(prompt) - 1: len(prompt) + len(answer) - 1].topk(5, -1)   # positions predicting each answer token
    assert ids.shape == (3, 5) and (ids == want.indices.numpy()).all()
    assert abs(lp.astype("float32") - want.values.numpy()).max() < 1e-2      # stored as fp16


def test_the_key_identifies_the_exact_token_sequence():
    assert example_key([1, 2, 3]) == example_key([1, 2, 3]) != example_key([1, 2, 4])

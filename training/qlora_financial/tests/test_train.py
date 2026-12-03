"""train.py's start-from-the-champion option, on a tiny made-up Llama (CPU, no download, no TRL)."""
import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from training.qlora_financial.train import load_init_adapter, parse_args


def tiny(targets=("q_proj", "v_proj")):
    torch.manual_seed(0)
    base = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                        num_attention_heads=2, num_key_value_heads=2))
    return get_peft_model(base, LoraConfig(r=4, target_modules=list(targets), task_type="CAUSAL_LM"))


def lora(model):
    return {k: v for k, v in model.state_dict().items() if "lora_" in k}


def test_load_init_adapter_starts_from_the_saved_weights(tmp_path):
    champion = tiny()
    for p in lora(champion).values():
        p.copy_(torch.randn_like(p))  # a fresh adapter's B is all zeros: make it look trained
    champion.save_pretrained(tmp_path)
    fresh = tiny()
    assert any(not torch.equal(v, lora(champion)[k]) for k, v in lora(fresh).items())
    load_init_adapter(fresh, tmp_path)
    assert all(torch.equal(v, lora(champion)[k]) for k, v in lora(fresh).items())


def test_load_init_adapter_refuses_an_adapter_on_other_layers(tmp_path):
    tiny(targets=("q_proj",)).save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="not the same layers"):
        load_init_adapter(tiny(), tmp_path)


def test_without_the_new_options_nothing_changes(monkeypatch):
    monkeypatch.setattr("sys.argv", ["train"])
    args = parse_args()
    assert args.init_adapter is None and args.max_steps == -1


def test_seed_sets_the_trainers_seed_and_defaults_to_42(monkeypatch):
    pytest.importorskip("trl")  # sft_config builds TRL's SFTConfig; CI's training job has no trl
    from training.qlora_financial.train import sft_config
    for argv, seed in ((["train", "--smoke"], 42), (["train", "--smoke", "--seed", "7"], 7)):
        monkeypatch.setattr("sys.argv", argv)
        config = sft_config(parse_args())
        assert config.seed == seed and config.data_seed in (None, seed)  # None: data order follows seed


def test_full_mode_trains_all_weights_in_fp32_at_a_lower_rate_and_keeps_16_per_update(monkeypatch):
    pytest.importorskip("trl")  # sft_config builds TRL's SFTConfig; CI's training job has no trl
    import torch
    from training.qlora_financial.train import sft_config
    monkeypatch.setattr("sys.argv", ["train", "--full"])
    full = sft_config(parse_args())
    assert full.learning_rate == 1e-5 and full.save_strategy == "no"            # one save, at the end
    assert full.model_init_kwargs["dtype"] == torch.float32                    # fp32 master weights, bf16 compute
    assert full.per_device_train_batch_size * full.gradient_accumulation_steps == 16  # 1 GPU here: 1 x 16
    monkeypatch.setattr("sys.argv", ["train"])
    assert sft_config(parse_args()).learning_rate == 2e-4                       # the add-on recipe is unchanged


def test_base_model_chat_rows_end_of_turn_copies_end_of_document_and_headers_get_the_average():
    from types import SimpleNamespace
    from training.qlora_financial.train import init_chat_rows
    ids = {"<|end_of_text|>": 26, "<|start_header_id|>": 28, "<|end_header_id|>": 29, "<|eot_id|>": 31}
    tok = SimpleNamespace(convert_tokens_to_ids=ids.__getitem__)
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=2, tie_word_embeddings=False))
    emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    before_head = head.detach().clone()
    init_chat_rows(model, tok)
    assert torch.equal(emb[31], emb[26]) and torch.equal(head[31], head[26])    # end of turn = end of document
    assert torch.allclose(emb[28], emb[:26].mean(0)) and torch.allclose(emb[29], emb[:26].mean(0))
    assert torch.equal(head[:31], before_head[:31])                              # nothing else changed


def test_matching_loss_is_zero_when_the_student_already_matches_the_teacher():
    from training.qlora_financial.train import kd_sum
    t_lp = torch.log_softmax(torch.tensor([[2.0, 1.0, 0.0], [0.5, 0.2, -1.0]]), -1)   # teacher's top-3, 2 tokens
    t_ids = torch.tensor([[4, 1, 7], [0, 2, 3]])
    student = torch.full((2, 10), -5.0)
    student.scatter_(1, t_ids, t_lp)                      # same shape over the teacher's top words
    assert kd_sum(student, t_ids, t_lp).abs() < 1e-5
    uniform = torch.zeros(2, 10)                          # a student with no opinion pays a positive price
    p = t_lp.exp() / t_lp.exp().sum(-1, keepdim=True)
    want = (p * (p.log() - torch.log(torch.full((2, 3), 1 / 3)))).sum()
    assert torch.allclose(kd_sum(uniform, t_ids, t_lp), want, atol=1e-5)


def test_the_answer_is_the_labelled_tail_of_one_example():
    from training.qlora_financial.train import answer_length
    assert answer_length(torch.tensor([-100, -100, -100, 5, 6, 7])) == 3
    with pytest.raises(AssertionError):
        answer_length(torch.tensor([-100, 5, -100, 7]))  # not one tail: padding or several answers

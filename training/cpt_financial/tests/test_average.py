import pytest

torch = pytest.importorskip("torch")


def _tiny(path, seed):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1)
    LlamaForCausalLM(cfg).save_pretrained(path)
    return LlamaForCausalLM.from_pretrained(path).state_dict()


def test_mix_is_alpha_of_the_reader_plus_the_rest_of_the_original(tmp_path):
    from transformers import LlamaForCausalLM
    from training.cpt_financial.average import average
    reader, original = _tiny(tmp_path / "r", 0), _tiny(tmp_path / "o", 1)
    average(tmp_path / "r", tmp_path / "o", 0.25, tmp_path / "mix", dtype=torch.float32)
    mix = LlamaForCausalLM.from_pretrained(tmp_path / "mix").state_dict()
    for k in mix:
        assert torch.allclose(mix[k], 0.25 * reader[k] + 0.75 * original[k], atol=1e-6), k

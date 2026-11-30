import numpy as np

from training.corpus_prep.general_text import token_budget, write_general
from training.corpus_prep.prepare_corpus import ShardWriter
from training.corpus_prep.tests.test_prepare_corpus import CharTokenizer


def test_budget_makes_general_text_the_given_share_of_everything(tmp_path):
    np.zeros(850, dtype=np.uint32).tofile(tmp_path / "train_000.bin")  # 850 filing tokens
    np.zeros(5, dtype=np.uint32).tofile(tmp_path / "val_000.bin")      # held out: not counted
    assert token_budget(tmp_path, share=0.15) == 150                     # 150 / (850 + 150) = 15%


def test_write_general_stops_once_the_budget_is_reached(tmp_path):
    w = ShardWriter(tmp_path, "gen", CharTokenizer())
    encoded = (w.encode(t) for t in ["abc", "defg", "hi", "never read"])  # workers do this part
    docs, tokens = write_general(encoded, w, budget=8)
    w.close()
    assert (docs, tokens) == (2, 9)  # "abc"+end = 4, "defg"+end = 5: 9 >= 8, stop (whole documents only)
    assert np.fromfile(tmp_path / "gen_000.bin", dtype="uint32").tolist()[:4] == [97, 98, 99, 200_000]

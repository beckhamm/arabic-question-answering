from pathlib import Path

import pytest
import torch

from arqa.data import load_squad, trainable
from arqa.features import build_tokenizer, collate, make_features
from arqa.model import ReaderConfig, TinyReader
from arqa.reader import MODEL_DIR, TinyQA, evaluate_reader


def tiny(vocab):
    return TinyReader(ReaderConfig(vocab_size=vocab, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_len=64))


def test_forward_shapes_and_mlm(squad_file):
    ex = trainable(load_squad(squad_file))
    tok = build_tokenizer([e.context for e in ex] + [e.question for e in ex], vocab_size=200)
    m = tiny(tok.get_vocab_size())
    ids, seg, s, e = collate(make_features(ex, tok, max_len=64))
    start, end = m(ids, seg)
    assert start.shape == ids.shape == end.shape
    assert m.mlm_logits(ids, seg).shape == (*ids.shape, tok.get_vocab_size())


def test_overfits_two_questions(squad_file):
    """A wiring check: the reader can memorise two answers."""
    torch.manual_seed(0)
    ex = trainable(load_squad(squad_file))
    tok = build_tokenizer([e.context for e in ex] + [e.question for e in ex], vocab_size=200)
    m = tiny(tok.get_vocab_size())
    m.cfg.dropout = 0.0
    ids, seg, s, e = collate(make_features(ex, tok, max_len=64))
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(150):
        a, b = m(ids, seg)
        loss = torch.nn.functional.cross_entropy(a, s) + torch.nn.functional.cross_entropy(b, e)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    assert evaluate_reader(TinyQA(m, tok), ex)["f1"] > 90


@pytest.mark.skipif(not (Path(MODEL_DIR) / "reader.pt").exists(), reason="trained model not present")
def test_shipped_model_answers_a_simple_question():
    out = TinyQA().answer("متى تأسست جامعة القاهرة؟", "تأسست جامعة القاهرة عام 1908 باسم الجامعة المصرية.")
    assert out["answer"] and out["end"] > out["start"]

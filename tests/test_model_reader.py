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


def test_hf_reader_with_a_tiny_random_model(squad_file, tmp_path):
    """Exercise HFQA's windowing and span decoding offline, with a random BERT and a locally trained tokenizer."""
    from transformers import BertConfig, BertForQuestionAnswering, PreTrainedTokenizerFast

    from arqa.reader import HFQA

    ex = trainable(load_squad(squad_file))
    bpe = build_tokenizer([e.context for e in ex] + [e.question for e in ex], vocab_size=200)
    bpe.save(str(tmp_path / "tok.json"))
    tok = PreTrainedTokenizerFast(tokenizer_file=str(tmp_path / "tok.json"), pad_token="[PAD]", cls_token="[CLS]",
                                  sep_token="[SEP]", unk_token="[UNK]", mask_token="[MASK]")
    tok._tokenizer.post_processor = __import__("tokenizers").processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    model = BertForQuestionAnswering(BertConfig(vocab_size=tok.vocab_size, hidden_size=32, num_hidden_layers=1,
                                                num_attention_heads=2, intermediate_size=64,
                                                max_position_embeddings=128))
    qa = HFQA("local-random", max_len=48, stride=16, model=model, tokenizer=tok)
    long_ex = ex[0]
    long_ex.context = long_ex.context * 4
    outs = qa.answer_batch(ex)
    assert len(outs) == len(ex)
    for o, e in zip(outs, ex):
        assert e.context[o["start"]:o["end"]] == o["answer"] and o["answer"]

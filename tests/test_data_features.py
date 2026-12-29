from arqa.data import load_squad, passages, trainable
from arqa.features import CLS, SEP, build_tokenizer, make_features


def test_load_repairs_offsets_and_flags_missing(squad_file):
    ex = load_squad(squad_file)
    assert len(ex) == 3
    assert ex[1].context[ex[1].starts[0]:].startswith("نهر النيل")
    assert ex[2].starts == [-1]
    assert len(trainable(ex)) == 2 and len(passages(ex)) == 1


def test_features_label_the_answer_span(squad_file):
    ex = trainable(load_squad(squad_file))
    tok = build_tokenizer([e.context for e in ex] + [e.question for e in ex] * 5, vocab_size=300)
    feats = make_features(ex, tok, max_len=64, stride=16)
    for f in feats:
        assert f.ids[0] == CLS and f.ids[-1] == SEP and len(f.ids) <= 64
        if f.start:
            e = ex[f.example_index]
            span = e.context[f.offsets[f.start][0]:f.offsets[f.end][1]]
            assert span == e.answers[0]
    assert any(f.start for f in feats)


def test_long_context_is_windowed(squad_file):
    ex = trainable(load_squad(squad_file))
    ex[0].context = ex[0].context * 8
    tok = build_tokenizer([ex[0].context, ex[0].question], vocab_size=200)
    assert len(make_features(ex[:1], tok, max_len=48, stride=16)) > 1

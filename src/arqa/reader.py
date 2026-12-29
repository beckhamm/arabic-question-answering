"""Readers behind one interface: ``answer(question, context) -> {"answer", "score", "start", "end"}``.

* ``TinyQA``: the small reader trained from scratch in this repo (ships in models/tiny-reader).
* ``HFQA``: any extractive-QA model from the Hugging Face Hub, via ``transformers`` (downloaded on first use).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .data import Example
from .text import best_over_truths, exact_match, f1_score

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "tiny-reader"


class TinyQA:
    name = "tiny-reader"

    def __init__(self, model=None, tok=None, model_dir: str | Path = MODEL_DIR, max_len: int | None = None):
        import torch

        from .features import load_tokenizer
        from .model import ReaderConfig, TinyReader

        if model is None:
            cfg = ReaderConfig(**json.loads((Path(model_dir) / "config.json").read_text()))
            model = TinyReader(cfg)
            state = torch.load(Path(model_dir) / "reader.pt", map_location="cpu")
            model.load_state_dict({k: v.float() for k, v in state.items()}, strict=False)
            tok = load_tokenizer(Path(model_dir) / "tokenizer.json")
        self.model, self.tok = model.eval(), tok
        self.max_len = max_len or model.cfg.max_len

    def answer_batch(self, examples: list[Example]) -> list[dict]:
        import torch

        from .features import collate, make_features

        feats = make_features(examples, self.tok, max_len=self.max_len, stride=96, with_labels=False)
        best = [(-1e18, "", -1, -1)] * len(examples)
        with torch.no_grad():
            for i in range(0, len(feats), 64):
                chunk = feats[i:i + 64]
                ids, seg, _, _ = collate(chunk)
                sl, el = self.model(ids, seg)
                for f, s_log, e_log in zip(chunk, sl.numpy(), el.numpy()):
                    from .features import best_span

                    score, s, e = best_span(s_log[: len(f.ids)], e_log[: len(f.ids)], f.offsets)
                    if score > best[f.example_index][0] and f.offsets[s] is not None:
                        cs, ce = f.offsets[s][0], f.offsets[e][1]
                        ctx = examples[f.example_index].context
                        best[f.example_index] = (score, ctx[cs:ce], cs, ce)
        return [{"answer": a, "score": float(sc), "start": s, "end": e} for sc, a, s, e in best]

    def answer(self, question: str, context: str) -> dict:
        return self.answer_batch([Example("q", question, context, [])])[0]


class HFQA:
    """Hugging Face extractive QA model, e.g. a multilingual or Arabic model fine-tuned on SQuAD-style data."""

    def __init__(self, model_id: str | None = None):
        from transformers import pipeline

        self.name = model_id or os.getenv("HF_QA_MODEL", "deepset/xlm-roberta-base-squad2")
        self.pipe = pipeline("question-answering", model=self.name, tokenizer=self.name, device=-1)

    def answer_batch(self, examples: list[Example]) -> list[dict]:
        outs = self.pipe([{"question": e.question, "context": e.context} for e in examples], batch_size=8,
                         max_answer_len=60, handle_impossible_answer=False)
        outs = outs if isinstance(outs, list) else [outs]
        return [{"answer": o["answer"], "score": float(o["score"]), "start": o["start"], "end": o["end"]}
                for o in outs]

    def answer(self, question: str, context: str) -> dict:
        return self.answer_batch([Example("q", question, context, [])])[0]


def evaluate_reader(reader, examples: list[Example], keep_predictions: bool = False) -> dict:
    preds = reader.answer_batch(examples)
    em = [best_over_truths(exact_match, p["answer"], e.answers) for p, e in zip(preds, examples)]
    f1 = [best_over_truths(f1_score, p["answer"], e.answers) for p, e in zip(preds, examples)]
    res = {"n": len(examples), "em": round(100 * float(np.mean(em)), 2), "f1": round(100 * float(np.mean(f1)), 2)}
    if keep_predictions:
        res["predictions"] = [{"id": e.qid, "question": e.question, "gold": e.answers[0], "pred": p["answer"],
                               "f1": round(f, 3)} for e, p, f in zip(examples, preds, f1)]
    return res

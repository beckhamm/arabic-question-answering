"""Non-learned reading baselines, to put the trained readers in context.

* ``first_sentence``: answer with the paragraph's first sentence.
* ``best_sentence``: the sentence (or clause) with the most question words in it, minus those question words.
"""
from __future__ import annotations

import re

from .retriever import tokenize

SENT = re.compile(r"(?<=[.!؟?،;؛:])\s+")


class SentenceBaseline:
    def __init__(self, mode: str = "best_sentence"):
        self.name = mode
        self.mode = mode

    def answer(self, question: str, context: str) -> dict:
        parts = [p for p in SENT.split(context) if p.strip()]
        if not parts:
            return {"answer": "", "score": 0.0, "start": 0, "end": 0}
        if self.mode == "first_sentence":
            best, score = parts[0], 0.0
        else:
            q = set(tokenize(question))
            scored = [(len(q & set(tokenize(p))), -i, p) for i, p in enumerate(parts)]
            score, _, best = max(scored)
            keep = [w for w in best.split() if not (set(tokenize(w)) & q)]
            best = " ".join(keep) or best
        start = max(0, context.find(best))
        return {"answer": best, "score": float(score), "start": start, "end": start + len(best)}

    def answer_batch(self, examples):
        return [self.answer(e.question, e.context) for e in examples]

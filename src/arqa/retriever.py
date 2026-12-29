"""BM25 passage retrieval for open-domain questions (no context given)."""
from __future__ import annotations

import math
import re
from collections import Counter

from .text import normalize

# Frequent Arabic function words and question words that carry no topic.
STOP = {normalize(w) for w in (
    "في من على الى إلى عن ما ماذا متى اين أين كيف لماذا كم هل هو هي هم التي الذي الذين ان أن إن كان كانت "
    "مع او أو ثم قد لا لم لن هذا هذه ذلك تلك كل بين حتى عند بعد قبل منذ اي أي ايه مين امتى فين ازاي".split()
)}
PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")


def light_stem(word: str) -> str:
    """Strip the conjunction wa-, one common prefix (and the definite article) and a few suffixes."""
    if word.startswith("و") and len(word) >= 5:
        word = word[1:]
    for p in PREFIXES:
        if word.startswith(p) and len(word) - len(p) >= 3:
            word = word[len(p):]
            break
    for s in ("ات", "ون", "ين", "ها", "ه"):
        if word.endswith(s) and len(word) - len(s) >= 3:
            return word[: -len(s)]
    return word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[\u0621-\u064A0-9a-zA-Z]+", normalize(text).lower())
    return [light_stem(w) for w in words if w not in STOP and len(w) > 1]


class BM25Index:
    def __init__(self, passages: list[dict], k1: float = 1.5, b: float = 0.75):
        self.passages = passages
        self.docs = [tokenize(p.get("title", "") + " " + p["text"]) for p in passages]
        self.k1, self.b = k1, b
        self.avgdl = sum(map(len, self.docs)) / max(1, len(self.docs))
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def search(self, query: str, k: int = 3) -> list[tuple[dict, float]]:
        q = tokenize(query)
        scores = []
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            norm = self.k1 * (1 - self.b + self.b * len(d) / self.avgdl)
            s = sum(self.idf.get(t, 0) * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q if t in tf)
            scores.append((s, i))
        scores.sort(reverse=True)
        return [(self.passages[i], s) for s, i in scores[:k]]


def recall_at_k(index: BM25Index, examples, ks=(1, 3, 5, 10)) -> dict:
    """Share of questions whose own paragraph is in the top k retrieved passages."""
    text_to_id = {p["text"]: p["id"] for p in index.passages}
    hits = {k: 0 for k in ks}
    for e in examples:
        got = [p["id"] for p, _ in index.search(e.question, k=max(ks))]
        gold = text_to_id[e.context]
        for k in ks:
            hits[k] += gold in got[:k]
    return {f"recall@{k}": round(hits[k] / len(examples), 4) for k in ks}

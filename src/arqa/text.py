"""Arabic text normalisation and the SQuAD-style EM / F1 metrics used for evaluation."""
from __future__ import annotations

import re
import string
from collections import Counter

DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")  # harakat + tatweel
ARABIC_PUNCT = "،؛؟«»…“”–—ـ"
_PUNCT = set(string.punctuation) | set(ARABIC_PUNCT)


def normalize(text: str) -> str:
    """Light normalisation for matching: drop diacritics, unify alef / ya / ta marbuta forms."""
    text = DIACRITICS.sub("", text)
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", text).strip()


def normalize_answer(text: str) -> str:
    """Normalisation for scoring: as ``normalize`` plus punctuation removal and the definite article 'ال'."""
    text = normalize(text)
    text = "".join(ch for ch in text if ch not in _PUNCT)
    words = [w[2:] if w.startswith("ال") and len(w) > 3 else w for w in text.split()]
    words = [w[1:] if w.startswith("و") and len(w) > 3 and w[1:].startswith("ال") else w for w in words]
    return " ".join(words)


def f1_score(prediction: str, truth: str) -> float:
    p, t = normalize_answer(prediction).split(), normalize_answer(truth).split()
    common = Counter(p) & Counter(t)
    same = sum(common.values())
    if not p or not t:
        return float(p == t)
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(t)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(truth))


def best_over_truths(metric, prediction: str, truths: list[str]) -> float:
    return max(metric(prediction, t) for t in truths)

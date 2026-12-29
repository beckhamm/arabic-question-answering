"""Subword tokenizer (trained on the corpus) and sliding-window features for the reader."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers, trainers

SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
PAD, UNK, CLS, SEP, MASK = range(5)


def build_tokenizer(texts, vocab_size: int = 16000) -> Tokenizer:
    """BPE tokenizer whose normaliser keeps character offsets into the *original* text."""
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.normalizer = normalizers.Sequence([
        normalizers.Replace(Regex(r"[\u0610-\u061A\u064B-\u065F\u0670\u0640]"), ""),
        normalizers.Replace(Regex("[إأآٱ]"), "ا"),
        normalizers.Replace("ى", "ي"),
        normalizers.Lowercase(),
    ])
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation(), pre_tokenizers.Digits(individual_digits=True),
    ])
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIALS,
                                  show_progress=False)
    tok.train_from_iterator(texts, trainer)
    return tok


def load_tokenizer(path: str | Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


@dataclass
class Feature:
    example_index: int
    ids: np.ndarray            # (L,)
    segments: np.ndarray       # (L,)
    offsets: list              # per token: (start, end) char offsets into the context, or None
    start: int = 0             # answer token positions (0 = [CLS] when the answer is outside this window)
    end: int = 0


def make_features(examples, tok: Tokenizer, max_len: int = 384, max_q: int = 64, stride: int = 128,
                  with_labels: bool = True) -> list[Feature]:
    feats = []
    for ei, ex in enumerate(examples):
        q = tok.encode(ex.question).ids[:max_q]
        c = tok.encode(ex.context)
        c_ids, c_off = c.ids, c.offsets
        room = max_len - len(q) - 3
        a_s = a_e = None
        if with_labels and ex.starts and ex.starts[0] >= 0:
            cs, ce = ex.starts[0], ex.starts[0] + len(ex.answers[0])
            toks = [i for i, (s, e) in enumerate(c_off) if e > cs and s < ce]
            if toks:
                a_s, a_e = toks[0], toks[-1]
        pos = 0
        while True:
            win = range(pos, min(pos + room, len(c_ids)))
            ids = [CLS, *q, SEP, *(c_ids[i] for i in win), SEP]
            seg = [0] * (len(q) + 2) + [1] * (len(win) + 1)
            off = [None] * (len(q) + 2) + [c_off[i] for i in win] + [None]
            s = e = 0
            if a_s is not None and win.start <= a_s and a_e < win.stop:
                s, e = a_s - win.start + len(q) + 2, a_e - win.start + len(q) + 2
            feats.append(Feature(ei, np.array(ids, dtype=np.int64), np.array(seg, dtype=np.int64), off, s, e))
            if win.stop >= len(c_ids):
                break
            pos += stride
    return feats


def collate(batch: list[Feature]):
    import torch

    L = max(len(f.ids) for f in batch)
    ids = torch.full((len(batch), L), PAD, dtype=torch.long)
    seg = torch.zeros((len(batch), L), dtype=torch.long)
    for i, f in enumerate(batch):
        ids[i, : len(f.ids)] = torch.from_numpy(f.ids)
        seg[i, : len(f.segments)] = torch.from_numpy(f.segments)
    starts = torch.tensor([f.start for f in batch])
    ends = torch.tensor([f.end for f in batch])
    return ids, seg, starts, ends


def best_span(start_logits: np.ndarray, end_logits: np.ndarray, offsets: list, max_answer: int = 40,
              top: int = 20):
    """Highest-scoring valid span (inside the context, start <= end, bounded length)."""
    valid = np.array([o is not None for o in offsets])
    s_log = np.where(valid, start_logits, -1e9)
    e_log = np.where(valid, end_logits, -1e9)
    best = (-1e18, 0, 0)
    for s in np.argsort(-s_log)[:top]:
        for e in np.argsort(-e_log)[:top]:
            if valid[s] and valid[e] and s <= e < s + max_answer:
                score = s_log[s] + e_log[e]
                if score > best[0]:
                    best = (float(score), int(s), int(e))
    return best

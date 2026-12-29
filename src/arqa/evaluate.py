"""Evaluate retrieval and readers on the ARCD test set.

Run: ``PYTHONPATH=src python -m arqa.evaluate`` (tiny reader + BM25)
     ``PYTHONPATH=src python -m arqa.evaluate --reader hf --hf-model <hub id>`` (any Hugging Face QA model)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import load_squad, passages
from .retriever import BM25Index, recall_at_k
from .text import best_over_truths, exact_match, f1_score

ROOT = Path(__file__).resolve().parents[2]


def open_domain(reader, index, examples, k=3) -> dict:
    """Retrieve k passages, read each, keep the highest-scoring answer."""
    em, f1 = [], []
    for e in examples:
        best = max((reader.answer(e.question, p["text"]) for p, _ in index.search(e.question, k=k)),
                   key=lambda o: o["score"])
        em.append(best_over_truths(exact_match, best["answer"], e.answers))
        f1.append(best_over_truths(f1_score, best["answer"], e.answers))
    return {"em": round(100 * float(np.mean(em)), 2), "f1": round(100 * float(np.mean(f1)), 2), "k": k}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "data" / "raw"))
    p.add_argument("--reader", choices=["tiny", "hf", "first_sentence", "best_sentence"], default="tiny")
    p.add_argument("--hf-model", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    from .reader import HFQA, TinyQA, evaluate_reader

    test = load_squad(Path(a.data) / "arcd-test.json")
    pool = passages(load_squad(Path(a.data) / "arcd-train.json") + test)
    index = BM25Index(pool)
    if a.reader == "hf":
        reader = HFQA(a.hf_model)
    elif a.reader in ("first_sentence", "best_sentence"):
        from .baselines import SentenceBaseline

        reader = SentenceBaseline(a.reader)
    else:
        reader = TinyQA()
    res = {
        "reader": reader.name,
        "arcd_test_questions": len(test),
        "passage_pool": len(pool),
        "retrieval_bm25": recall_at_k(index, test),
        "reading_with_gold_paragraph": {k: v for k, v in evaluate_reader(reader, test).items() if k != "predictions"},
        "open_domain_top3": open_domain(reader, index, test, k=3),
    }
    name = a.out or f"eval_{reader.name.replace('/', '__')}.json"
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / name).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return res


if __name__ == "__main__":
    main()

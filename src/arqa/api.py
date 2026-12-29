"""FastAPI service: ``POST /ask`` with a question and (optionally) a context.

Run: ``PYTHONPATH=src uvicorn arqa.api:app``. Reader choice: ``READER=hf`` (default: a pretrained Hugging Face
model, ``HF_QA_MODEL=<hub id>``), ``READER=tiny`` (the from-scratch experiment, after ``make train``) or
``READER=heuristic`` (no model). If a model cannot be loaded, the service uses the heuristic.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .retriever import BM25Index

ROOT = Path(__file__).resolve().parents[2]
PASSAGES = ROOT / "data" / "passages.jsonl"

app = FastAPI(title="Arabic Question Answering", version="1.0.0",
              description="Extractive Arabic QA: give a question and a paragraph, or let BM25 find the paragraph.")


@lru_cache(maxsize=1)
def reader():
    """``READER=hf`` (default), ``tiny`` or ``heuristic``. Falls back to the heuristic when a model can't load."""
    choice = os.getenv("READER", "hf")
    try:
        if choice == "hf":
            from .reader import HFQA

            return HFQA()
        if choice == "tiny":
            from .reader import TinyQA

            return TinyQA()
    except Exception as e:  # no network, no transformers, unknown model id, no trained weights
        print(f"reader '{choice}' unavailable ({type(e).__name__}); using the sentence heuristic")
    from .baselines import SentenceBaseline

    return SentenceBaseline("best_sentence")


@lru_cache(maxsize=1)
def index() -> BM25Index:
    rows = [json.loads(x) for x in PASSAGES.read_text(encoding="utf-8").splitlines() if x.strip()]
    return BM25Index(rows)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500, examples=["متى تأسست جامعة القاهرة؟"])
    context: str | None = Field(None, max_length=20000, description="Paragraph to read; omit to search.")
    top_k: int = Field(3, ge=1, le=10, description="Passages to read when no context is given.")


class AskResponse(BaseModel):
    answer: str
    score: float
    context: str
    start: int
    end: int
    source: str
    reader: str


@app.get("/health")
def health():
    return {"status": "ok", "reader": reader().name, "passages": len(index().passages)}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    r = reader()
    if req.context:
        out = r.answer(req.question, req.context)
        return {**out, "context": req.context, "source": "given", "reader": r.name}
    best = None
    for passage, _ in index().search(req.question, k=req.top_k):
        out = r.answer(req.question, passage["text"])
        if best is None or out["score"] > best[0]["score"]:
            best = (out, passage)
    out, passage = best
    return {**out, "context": passage["text"], "source": f"retrieved: {passage.get('title', '')}", "reader": r.name}

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from arqa import api
from arqa.retriever import BM25Index, light_stem, tokenize

PASSAGES = [{"id": 0, "title": "القاهرة", "text": "تأسست جامعة القاهرة عام 1908 في الجيزة."},
            {"id": 1, "title": "النيل", "text": "نهر النيل أطول أنهار العالم ويمر بعدة دول."}]


def test_tokenize_and_stem():
    assert light_stem("والجامعات") == "جامع"
    assert "متي" not in tokenize("متى تأسست الجامعة؟")


def test_bm25_finds_the_right_passage():
    idx = BM25Index(PASSAGES)
    assert idx.search("ما أطول نهر في العالم؟", k=1)[0][0]["id"] == 1
    assert idx.search("متى تأسست جامعة القاهرة", k=1)[0][0]["id"] == 0


class FakeReader:
    name = "fake"

    def answer(self, q, c):
        i = c.find("1908")
        return {"answer": "1908" if i >= 0 else "", "score": float(i >= 0), "start": max(i, 0),
                "end": max(i, 0) + 4 * (i >= 0)}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "reader", lambda: FakeReader())
    monkeypatch.setattr(api, "index", lambda: BM25Index(PASSAGES))
    return TestClient(api.app)


def test_ask_with_context(client):
    r = client.post("/ask", json={"question": "متى؟", "context": "سنة 1908 تأسست"}).json()
    assert r["answer"] == "1908" and r["source"] == "given"


def test_ask_open_domain_picks_best_passage(client):
    r = client.post("/ask", json={"question": "متى تأسست جامعة القاهرة؟"}).json()
    assert r["answer"] == "1908" and r["source"].startswith("retrieved")
    assert client.get("/health").json()["passages"] == 2


def test_bundled_passages_exist():
    assert (Path(api.PASSAGES)).exists()


def test_sentence_baselines():
    from arqa.baselines import SentenceBaseline

    ctx = "ولد أحمد في القاهرة. وتخرج من جامعة القاهرة عام 1990. ثم عمل مهندسًا في الإسكندرية."
    out = SentenceBaseline("best_sentence").answer("متى تخرج أحمد من الجامعة؟", ctx)
    assert "1990" in out["answer"]
    assert SentenceBaseline("first_sentence").answer("x", ctx)["answer"].startswith("ولد")

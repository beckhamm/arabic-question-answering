import json

import pytest

CTX = ("تأسست جامعة القاهرة عام 1908 باسم الجامعة المصرية، وتقع في محافظة الجيزة. "
       "ويعد نهر النيل أطول أنهار العالم، ويمر بإحدى عشرة دولة إفريقية.")


@pytest.fixture
def squad_file(tmp_path):
    def qa(q, a, i):
        return {"question": q, "id": i, "answers": [{"text": a, "answer_start": CTX.find(a) + (3 if i == "2" else 0)}]}

    data = {"version": "1.1", "data": [{"title": "مصر", "paragraphs": [{"context": CTX, "qas": [
        qa("متى تأسست جامعة القاهرة؟", "عام 1908", "1"),
        qa("ما هو أطول أنهار العالم؟", "نهر النيل", "2"),  # wrong offset on purpose: must be repaired
        qa("أين تقع الجامعة؟", "غير موجود في النص", "3"),
    ]}]}]}
    p = tmp_path / "toy.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return p

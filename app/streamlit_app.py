"""Streamlit front end (right-to-left). Calls the FastAPI service if API_URL is set, otherwise runs locally.

Run: ``streamlit run app/streamlit_app.py``
"""
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

API_URL = os.getenv("API_URL")

st.set_page_config(page_title="سؤال وجواب بالعربي", page_icon="📖", layout="centered")
st.markdown("<style>.stApp, textarea, input {direction: rtl; text-align: right;}</style>", unsafe_allow_html=True)
st.title("📖 نظام سؤال وجواب بالعربي")
st.caption("اكتب سؤالًا، والصق فقرة لو عندك، أو سيبها فاضية والنظام هيدور على فقرة مناسبة.")

EXAMPLE_Q = "متى تأسست جامعة القاهرة؟"
EXAMPLE_C = ("جامعة القاهرة هي جامعة حكومية مصرية تأسست عام 1908 باسم الجامعة المصرية، "
             "وتقع في محافظة الجيزة، وتعد ثاني أقدم مؤسسة للتعليم العالي في مصر بعد الأزهر.")

question = st.text_input("السؤال", EXAMPLE_Q)
context = st.text_area("الفقرة (اختياري)", EXAMPLE_C, height=150)


def ask(q: str, c: str | None) -> dict:
    if API_URL:
        import httpx

        return httpx.post(f"{API_URL.rstrip('/')}/ask", json={"question": q, "context": c or None}, timeout=60).json()
    from arqa.api import AskRequest
    from arqa.api import ask as local_ask

    return local_ask(AskRequest(question=q, context=c or None))


if st.button("جاوب", type="primary") and question.strip():
    with st.spinner("بيقرأ..."):
        res = ask(question, context.strip())
    st.success(res["answer"] or "مفيش إجابة")
    ctx, s, e = res["context"], res["start"], res["end"]
    if 0 <= s < e <= len(ctx):
        st.markdown(ctx[:s] + f"**<mark>{ctx[s:e]}</mark>**" + ctx[e:], unsafe_allow_html=True)
    st.caption(f"المصدر: {res['source']} | النموذج: {res['reader']} | الثقة: {res['score']:.2f}")

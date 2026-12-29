from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_app_answers_with_offline_reader(monkeypatch):
    monkeypatch.setenv("READER", "heuristic")
    from arqa import api

    api.reader.cache_clear()
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.button[0].click().run()
    assert not at.exception
    assert "1908" in at.success[0].value

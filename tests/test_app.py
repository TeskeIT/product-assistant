"""The chat page, run headless with a fake search and a fake model (no Qdrant, no Ollama)."""

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

HITS = [{"id": "1", "doc": "Hartmann", "page": 1, "context": "[Hartmann | page 1]",
         "text": "Peha-soft nitrile fino: purple-coloured, non-sterile."}]


def fake_call(system, user, schema):
    if schema.__name__ == "Rewrite":
        return json.dumps({"question": "Are Peha-soft nitrile fino gloves sterile?"})
    if "sterile" in user.split("Sources:")[0]:
        return json.dumps({"status": "answered", "answer": "They are non-sterile.",
                           "claims": [{"statement": "non-sterile", "source": "S1", "quote": "non-sterile"}]})
    return json.dumps({"status": "answered", "answer": "They are purple.",
                       "claims": [{"statement": "purple", "source": "S1", "quote": "lilac"}]})


def test_chat_page_shows_answer_rewrite_and_quote_checks(monkeypatch):
    from product_assistant import llm
    from product_assistant.answer import rag

    monkeypatch.setattr(rag, "Retriever", lambda: (lambda question, k: HITS))
    monkeypatch.setattr(llm, "make_call", lambda model, usage=None: fake_call)
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "src" / "product_assistant" / "answer" / "app.py"), default_timeout=30).run()
    assert not at.exception
    at.chat_input[0].set_value("What colour are Peha-soft gloves?").run()
    page = " ".join(m.value for m in at.markdown)
    assert "They are purple." in page and "quote not in source" in page    # 'lilac' is not in S1
    at.chat_input[0].set_value("Are they sterile?").run()
    assert "Searched for: Are Peha-soft nitrile fino gloves sterile?" in " ".join(c.value for c in at.caption)
    assert "They are non-sterile." in " ".join(m.value for m in at.markdown)

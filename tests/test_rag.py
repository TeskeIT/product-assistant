"""Stage 6: quote verification and scoring, with a fake model and a fake retriever."""

import json
from pathlib import Path

from product_assistant.answer.rag import Claim, RagAnswer, answer_question, build_prompt, verify
from product_assistant.evaluate.answers import answer_contains, score_one

PROJECT = Path(__file__).resolve().parent.parent

HITS = [{"id": "1", "doc": "Hartmann", "page": 1, "context": "[Hartmann | page 1]",
         "text": "Peha-soft nitrile fino: purple-coloured, non-sterile. Shelf life: 3 years."},
        {"id": "2", "doc": "Ansell", "page": 2, "context": "[Ansell | page 2]",
         "text": "Microflex 92-134, palm thickness 0.07 mm"}]


def test_source_labels_are_limited_by_the_schema():
    import pytest
    from pydantic import ValidationError

    for bad in ("S1, S2", "N/A", "S9"):
        with pytest.raises(ValidationError):
            Claim(statement="x", source=bad, quote="x")


def test_quotes_are_checked_against_the_cited_source_only():
    # model_construct skips validation, to test labels a model could still send another way
    answer = RagAnswer.model_construct(status="answered", answer="Purple, shelf life 3 years.", claims=[
        Claim(statement="purple", source="S1", quote="purple-coloured"),
        Claim.model_construct(statement="3 years", source="[S1]", quote="Shelf  life: 3 years"),  # spacing: fine
        Claim(statement="thickness", source="S1", quote="palm thickness 0.07 mm"),     # it is in S2, not S1
        Claim.model_construct(statement="?", source="S9", quote="purple"),
        Claim(statement="?", source="S2", quote="0.08 mm")])
    assert [c["status"] for c in verify(answer, HITS)] == [
        "ok", "ok", "quote not in source", "unknown source", "quote not in source"]


def test_prompt_numbers_the_sources():
    prompt = build_prompt("What colour?", HITS)
    assert "[S1] [Hartmann | page 1]" in prompt and "[S2] [Ansell | page 2]" in prompt


def test_answer_question_end_to_end_with_a_fake_model():
    def call(system, user, schema):
        assert "only the numbered sources" in system and "[S1]" in user
        return json.dumps({"status": "answered",
                           "claims": [{"statement": "purple", "source": "S1", "quote": "purple-coloured"}],
                           "answer": "Peha-soft nitrile fino gloves are purple."})

    result = answer_question("What colour are Peha-soft gloves?", lambda q, k: HITS, call)
    assert result["status"] == "answered" and result["found"] and result["all_quotes_ok"]
    assert result["sources"][0]["label"] == "S1"


def test_scoring_outcomes():
    q = {"id": "g2", "doc": "Hartmann", "answer": [["purple"]], "evidence": [["purple"]]}
    sources = [h | {"label": f"S{i}"} for i, h in enumerate(HITS, start=1)]
    good = {"found": True, "answer": "They are purple.", "all_quotes_ok": True, "sources": sources,
            "claims": [{"source": "S1", "quote": "purple-coloured", "status": "ok", "hit": 1}]}
    assert score_one(q, good)["outcome"] == "correct" and score_one(q, good)["cited"]
    assert score_one(q, good | {"answer": "They are blue."})["outcome"] == "wrong"
    assert score_one(q, good | {"found": False, "claims": []})["outcome"] == "false refusal"
    u = {"id": "u1", "doc": "Ansell", "answer": None}
    assert score_one(u, good | {"found": False, "claims": []})["outcome"] == "refused"   # saved before status
    assert score_one(u, good)["outcome"] == "invented"
    assert score_one(u, good | {"status": "partly"})["outcome"] == "refused, partly"
    assert score_one(u, good | {"status": "answered"})["outcome"] == "invented"
    assert score_one(q, good | {"status": "not_in_sources"})["outcome"] == "false refusal"


def test_answer_needs_every_group():
    assert answer_contains("Hartmann Peha-soft and RS Pro 455-A265", [["peha-soft"], ["455-a265"]])
    assert not answer_contains("Only the Peha-soft", [["peha-soft"], ["455-a265"]])


def test_rag_key_is_valid():
    data = json.loads((PROJECT / "answer_keys" / "rag_questions.json").read_text(encoding="utf-8"))
    ids = [q["id"] for q in data["questions"]]
    assert len(ids) == len(set(ids)) == 30
    for q in data["questions"]:
        assert q["question"].endswith("?")
        if q["answer"] is None:
            assert q.get("note"), q["id"]          # why it cannot be answered
        else:
            assert q["answer"] and all(q["answer"]) and q["evidence"], q["id"]


def test_follow_up_is_rewritten_with_the_history_and_answered_without_it():
    from product_assistant.answer.rag import ChatSession

    seen = []

    def call(system, user, schema):
        seen.append((schema.__name__, user))
        if schema.__name__ == "Rewrite":
            assert "Assistant: Peha-soft nitrile fino gloves are purple." in user and "Are they sterile?" in user
            return json.dumps({"question": "Are Peha-soft nitrile fino gloves sterile?"})
        return json.dumps({"status": "answered",
                           "claims": [{"statement": "purple", "source": "S1", "quote": "purple-coloured"}],
                           "answer": "Peha-soft nitrile fino gloves are purple." if len(seen) == 1 else "Non-sterile."})

    session = ChatSession(lambda q, k: HITS, call)
    first = session.ask("What colour are Peha-soft gloves?")
    assert first["searched"] == first["asked"] and [n for n, _ in seen] == ["RagAnswer"]   # no history: no rewrite
    second = session.ask("Are they sterile?")
    assert second["searched"] == "Are Peha-soft nitrile fino gloves sterile?"
    assert "Conversation so far" not in seen[-1][1]          # the answer step never sees the history
    assert ChatSession(lambda q, k: HITS, call, rewrite=False).ask("Are they?")["searched"] == "Are they?"


def test_rewrite_check_needs_every_group_and_none_of_the_forbidden():
    from product_assistant.evaluate.answers import rewrite_ok

    turn = {"rewrite_must": [["92-134", "microflex"], ["palm thickness"]], "rewrite_must_not": [["q6"]]}
    assert rewrite_ok(turn, "What is the palm thickness of the Microflex 92-134 glove?")
    assert not rewrite_ok(turn, "What is the palm thickness of the Microflex 92-134 glove and the Q6?")
    assert not rewrite_ok(turn, "What is its palm thickness?")
    assert rewrite_ok({"question": "x"}, "anything") is None


def test_followup_key_is_valid():
    data = json.loads((PROJECT / "answer_keys" / "followup_conversations.json").read_text(encoding="utf-8"))
    follow = 0
    for conv in data["conversations"]:
        assert len(conv["turns"]) >= 2 and "rewrite_must" not in conv["turns"][0]
        for turn in conv["turns"][1:]:
            assert turn["rewrite_must"], conv["id"]
            follow += 1
    assert follow == 10


def test_follow_up_answer_citing_other_documents_is_off_topic():
    from product_assistant.evaluate.answers import turn_outcome

    turn = {"answer": [["pf-95bk"], ["98"]]}
    sources = [{"doc": "RS Pro"}, {"doc": "SW"}]
    listing = {"status": "answered", "answer": "RS Pro M: 85 mm. PF-95BK M: 98 mm.", "sources": sources,
               "claims": [{"hit": 1}, {"hit": 2}]}
    assert turn_outcome(turn, listing, "SW") == "off-topic"
    assert turn_outcome(turn, listing | {"claims": [{"hit": 2}]}, "SW") == "correct"
    assert turn_outcome(turn, listing) == "correct"          # first questions: no document given

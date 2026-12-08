"""EMDN classification: the code list, candidates, the pick and the scoring, with a small
made-up code list in the EMDN file layout (no Ollama, no Qdrant server)."""

import json
from pathlib import Path

import openpyxl

from product_assistant.classify.emdn import (build_index, build_prompt, candidates, classify, code_text,
                                             load_codes)
from product_assistant.evaluate.emdn import outcome
from product_assistant.search.pipeline import WordCountEmbedder

PROJECT = Path(__file__).resolve().parent.parent
ROWS = [("T", "T01", "GLOVES (EXCLUDING PERSONAL PROTECTIVE EQUIPMENT - PPE)", 2, "NO"),
        ("T", "T0102", "EXAMINATION / TREATMENT GLOVES", 3, "NO"),
        ("T", "T010202", "SYNTHETIC EXAMINATION / TREATMENT GLOVES", 4, "NO"),
        ("T", "T01020201", "VINYL EXAMINATION / TREATMENT GLOVES", 5, "YES"),
        ("T", "T01020204", "NITRILE EXAMINATION / TREATMENT GLOVES", 5, "YES"),
        ("Y", "Y1221", "WHEELCHAIRS", 3, "NO"),
        ("Y", "Y122103", "PUSH WHEELCHAIRS", 4, "YES"),
        ("Y", "Y122106", "REAR SELF-PROPELLED WHEELCHAIRS", 4, "YES")]


def emdn_file(tmp_path) -> Path:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append([None, None, "EMDN_v.2026", None, None, None])
    ws.append(["CATEGORY", "CATEGORY DESCRIPTION (v.2026)", "CODE", "TERM EMDN (v.2026)", "LEVEL",
               "TERMINAL LEVEL (YES/NO)"])
    for cat, code, term, level, terminal in ROWS:
        ws.append([cat, "", code, term, level, terminal])
    path = tmp_path / "emdn.xlsx"
    wb.save(path)
    return path


def test_codes_carry_their_ancestors(tmp_path):
    codes = {c["code"]: c for c in load_codes(emdn_file(tmp_path))}
    nitrile = codes["T01020204"]
    assert nitrile["terminal"] and nitrile["level"] == 5
    assert nitrile["path"] == ["GLOVES (EXCLUDING PERSONAL PROTECTIVE EQUIPMENT - PPE)",
                               "EXAMINATION / TREATMENT GLOVES", "SYNTHETIC EXAMINATION / TREATMENT GLOVES"]
    assert code_text(nitrile).startswith("NITRILE EXAMINATION / TREATMENT GLOVES | GLOVES")


def test_only_terminal_codes_become_candidates(tmp_path):
    from qdrant_client import QdrantClient

    client, embedder = QdrantClient(":memory:"), WordCountEmbedder()
    assert build_index(client, embedder, load_codes(emdn_file(tmp_path))) == 4
    found = candidates(client, embedder, "nitrile examination glove, powder free", k=4)
    assert found[0]["code"] == "T01020204"
    assert all(c["terminal"] for c in found)


def test_pick_is_verified_and_mapped_to_a_code():
    cands = [{"code": "Y122103", "term": "PUSH WHEELCHAIRS", "path": ["WHEELCHAIRS"]},
             {"code": "Y122106", "term": "REAR SELF-PROPELLED WHEELCHAIRS", "path": ["WHEELCHAIRS"]}]
    text = "KM-1500 (wheelchair)\nrear wheel size: 24 in"
    assert "C2: Y122106 REAR SELF-PROPELLED WHEELCHAIRS (WHEELCHAIRS)" in build_prompt(text, cands)

    def answer(**fields):
        return lambda system, user, schema: json.dumps(
            {"medical": "yes", "medical_quote": "wheelchair", "reason": "24 in", "candidate": "C2"} | fields)

    r = classify(text, cands, answer())
    assert r["decision"] == "Y122106" and r["quote_ok"] and r["candidates"] == ["Y122103", "Y122106"]
    assert classify(text, cands, answer(medical_quote="a hospital chair"))["quote_ok"] is False
    assert classify(text, cands, answer(candidate="none"))["decision"] == "unsure"
    assert classify(text, cands, answer(medical="no"))["decision"] == "not a medical device"


def test_outcomes():
    assert outcome("T01020204", "T01020204") == "exact"
    assert outcome("Y122106", "Y122103") == "branch"
    assert outcome("Y122106", "T01020204") == "wrong"
    assert outcome("Y122106", "not a medical device") == "not medical (wrong)"
    assert outcome(None, "not a medical device") == "not medical (right)"
    assert outcome(None, "T01020204") == "over-coded"


def test_emdn_key_is_valid():
    data = json.loads((PROJECT / "answer_keys" / "emdn_key.json").read_text(encoding="utf-8"))
    ids = [i["id"] for i in data["items"]]
    assert len(ids) == len(set(ids)) == 13
    for item in data["items"]:
        assert item["why"] and (item["code"] is None or item["code"][:5] in data["branches"])


def test_expansion_adds_the_siblings_of_the_best_groups(tmp_path):
    from product_assistant.classify.emdn import expand_by_branch

    codes = load_codes(emdn_file(tmp_path))
    found = [c | {"id": c["code"]} for c in codes if c["code"] == "Y122106"]
    out = expand_by_branch(found, codes)
    assert [c["code"] for c in out] == ["Y122106", "Y122103"] and out[1]["expanded"]
    assert len(expand_by_branch(found, codes, limit=1)) == 1


def test_model_written_query():
    from product_assistant.classify.emdn import describe

    call = lambda system, user, schema: json.dumps({"description": "manual wheelchair pushed by an attendant"})
    assert describe("Ergo Lite\nrear wheel size: 14 in", call) == "manual wheelchair pushed by an attendant"


def test_product_text_takes_values_from_every_variant(tmp_path, monkeypatch):
    from product_assistant.search import chunking
    from product_assistant.classify.emdn import product_text

    def m(name, value, unit):
        return {"name": name, "kind": "single", "value": value, "unit": unit}

    records = [{"name": "KM-5000", "category": "wheelchair", "attributes": [], "variants": [
                    {"key": "KM-5000 #1", "measurements": [m("seat_width", 450, "mm")]},
                    {"key": "KM-5000 #3", "measurements": [m("seat_width", 450, "mm"), m("rear_wheel_size", 24, "in")]}]},
               {"name": "Other", "variants": []}]
    path = tmp_path / "Karma.products.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    monkeypatch.setattr(chunking, "record_file", lambda doc: path)
    text = product_text("Karma", "KM-5000")
    assert "rear wheel size: 24 in" in text and text.count("seat width: 450 mm") == 1

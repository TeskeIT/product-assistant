"""Tests for chunking.py and retrieval_eval.py: the chunkers on small texts, the
evidence check, and a full build-and-search run with the word-count embedder and
Qdrant in memory (no Ollama, no Docker)."""

import json
from pathlib import Path

import pytest

from chunking import Chunk, fixed_chunks, records_chunks, recursive_chunks, split_recursive, table_row_texts
from retrieval_eval import WordCountEmbedder, build, has_evidence, search, squash

PROJECT = Path(__file__).resolve().parent.parent


def test_fixed_chunks_overlap_and_cover_the_page():
    page = "".join(str(i % 10) for i in range(2000))
    chunks = fixed_chunks("doc", [page], size=800, overlap=100)
    assert [len(c.text) for c in chunks] == [800, 800, 600]
    assert chunks[1].text[:100] == chunks[0].text[-100:]          # the overlap
    assert all(c.page == 1 and c.context == "[doc | page 1]" for c in chunks)


def test_recursive_split_keeps_lines_whole_when_it_can():
    text = "\n".join(f"line {i} " + "x" * 50 for i in range(40))
    pieces = split_recursive(text, 300)
    assert all(len(p) <= 300 for p in pieces)
    assert all(p.startswith("line ") for p in pieces)            # never cut inside a line
    assert "".join(pieces).replace("\n", "") == text.replace("\n", "")


def test_recursive_chunks_never_exceed_the_size():
    page = "word " * 1000
    assert max(len(c.text) for c in recursive_chunks("doc", [page], size=200)) <= 200


def test_table_rows_carry_their_headers_and_merged_cells_are_filled():
    grid = [["Product", "Seat width (mm)", "Total mass (kg)"],
            ["Ergo Lite", "410", "9.9"],
            [None, "460", "10.1"]]                                  # merged product cell
    assert table_row_texts(grid) == ["Product: Ergo Lite; Seat width (mm): 410; Total mass (kg): 9.9",
                                      "Product: Ergo Lite; Seat width (mm): 460; Total mass (kg): 10.1"]
    assert table_row_texts([["Maximum Speed", "Up to 6.25 mph"], ["Range", "19 miles"]]) == \
        ["Maximum Speed: Up to 6.25 mph", "Range: 19 miles"]


def test_records_name_the_product_in_every_variant_chunk():
    product = {"name": "KM-BT10", "manufacturer": "unknown", "category": "wheelchair",
               "attributes": [{"name": "series", "kind": "text", "text": "Active"}],
               "variants": [{"key": "KM-BT10 #1", "options": {"seat_width": "560"}, "measurements": [
                   {"name": "max_user_weight", "kind": "exact", "value": 250, "unit": "kg",
                    "source": {"file": "k.pdf", "page": 8}},
                   {"name": "length", "kind": "range", "min": 1180, "max": 1230, "unit": "mm"},
                   {"name": "total_mass", "kind": "exact", "value": 9.9, "unit": "kg", "condition": "Q"},
                   {"name": "maximum_speed", "kind": "max", "value": 10, "unit": "km/h",
                    "tolerance_plus": 10, "tolerance_minus": 5, "tolerance_is_percent": True}]}]}
    chunks = records_chunks("Karma", [product])
    variant = chunks[1]
    assert variant.page == 8 and "KM-BT10" in variant.context
    assert variant.text.splitlines()[1:] == ["max user weight: 250 kg", "length: 1180-1230 mm",
                                             "total mass: 9.9 kg [Q]", "maximum speed: up to 10 km/h (+10/-5 %)"]


def chunk(doc, text, context="[d]"):
    return {"doc": doc, "text": text, "context": context}


def test_evidence_needs_the_document_and_every_group():
    q = {"doc": "Karma", "evidence": [["km-bt10"], ["user weight"], ["250"]]}
    assert has_evidence(chunk("Karma", "max user weight: 250 kg", "[Karma | KM-BT10]"), q)
    assert not has_evidence(chunk("Karma", "KM-BT10 armrest 250"), q)            # no label
    assert not has_evidence(chunk("Other", "KM-BT10 max user weight: 250 kg"), q)  # other document
    assert squash("390 – 530  mm") == squash("390-530 mm")


def test_build_and_search_end_to_end_in_memory(tmp_path, monkeypatch):
    from qdrant_client import QdrantClient

    docs = {"strategy": [Chunk("fixed", "A", 1, "nitrile glove, colour purple, shelf life 3 years", "[A | page 1]"),
                         Chunk("fixed", "B", 1, "power wheelchair, maximum speed 10 km/h", "[B | page 1]",
                               {"n": 1})]}
    monkeypatch.setattr("retrieval_eval.all_chunks", lambda strategy: docs["strategy"])
    client, embedder = QdrantClient(":memory:"), WordCountEmbedder()
    assert build(client, embedder, ["fixed"]) == {"fixed": 2}
    top = search(client, embedder, "fixed", "what is the maximum speed of the wheelchair", k=1)
    assert top[0]["doc"] == "B" and top[0]["page"] == 1


def test_question_file_is_valid():
    data = json.loads((PROJECT / "answer_keys" / "retrieval_questions.json").read_text(encoding="utf-8"))
    ids = [q["id"] for q in data["questions"]]
    assert len(ids) == len(set(ids)) == 25
    raw = {p.stem for p in (PROJECT / "data" / "raw").glob("*.pdf")}
    for q in data["questions"]:
        assert q["question"].endswith("?") and q["evidence"] and all(q["evidence"])
        if raw:
            assert q["doc"] in raw, q["id"]


def test_fusion_ranks_by_reciprocal_rank_across_collections(monkeypatch):
    import retrieval_eval
    lists = {"fixed": [{"id": "a"}, {"id": "b"}, {"id": "c"}],
             "records": [{"id": "c"}, {"id": "d"}]}
    monkeypatch.setattr(retrieval_eval, "search", lambda client, emb, strategy, q, k: lists[strategy][:k])
    fused = retrieval_eval.search_fused(None, None, ["fixed", "records"], "q", k=3)
    # c: 1/63 + 1/61 beats a: 1/61 alone; then a, then b (1/62) and d (1/62) tie, b first
    assert [h["id"] for h in fused] == ["c", "a", "b"]

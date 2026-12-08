"""Tests for search/chunking.py and evaluate/retrieval.py: the chunkers on small texts, the
evidence check, and a full build-and-search run with the word-count embedder and
Qdrant in memory (no Ollama, no Docker)."""

import json
from pathlib import Path

import pytest

from product_assistant.search.chunking import (Chunk, fixed_chunks, records_chunks, recursive_chunks,
                                               split_recursive, table_row_texts)
from product_assistant.search import keywords
from product_assistant.search.pipeline import WordCountEmbedder, build, parse_part, search
from product_assistant.evaluate.retrieval import has_evidence, squash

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
    monkeypatch.setattr("product_assistant.search.pipeline.all_chunks", lambda strategy: docs["strategy"])
    client, embedder = QdrantClient(":memory:"), WordCountEmbedder()
    assert build(client, embedder, ["fixed"]) == {"fixed": 2}
    top = search(client, embedder, "fixed", "what is the maximum speed of the wheelchair", k=1)
    assert top[0]["doc"] == "B" and top[0]["page"] == 1


@pytest.mark.parametrize(("name", "count"), [("retrieval_questions.json", 25), ("retrieval_questions_hard.json", 20)])
def test_question_files_are_valid(name, count):
    data = json.loads((PROJECT / "answer_keys" / name).read_text(encoding="utf-8"))
    ids = [q["id"] for q in data["questions"]]
    assert len(ids) == len(set(ids)) == count
    raw = {p.stem for p in (PROJECT / "data" / "raw").glob("*.pdf")}
    for q in data["questions"]:
        assert q["question"].endswith("?") and q["evidence"] and all(q["evidence"])
        docs = q["doc"] if isinstance(q["doc"], list) else [q["doc"]]
        if raw:
            assert all(d in raw for d in docs), q["id"]


def test_a_question_can_have_several_right_documents():
    q = {"doc": ["A", "B"], "evidence": [["3 years"]]}
    assert has_evidence(chunk("B", "shelf life: 3 years"), q)
    assert not has_evidence(chunk("C", "shelf life: 3 years"), q)


def test_fusion_ranks_by_reciprocal_rank_across_collections(monkeypatch):
    from product_assistant.search import pipeline
    lists = {"fixed": [{"id": "a"}, {"id": "b"}, {"id": "c"}],
             "records": [{"id": "c"}, {"id": "d"}]}
    monkeypatch.setattr(pipeline, "search",
                        lambda client, emb, strategy, q, k, method="dense", docs=None: lists[strategy][:k])
    fused = pipeline.search_fused(None, None, ["fixed", "records"], "q", k=3)
    # c: 1/63 + 1/61 beats a: 1/61 alone; then a, then b (1/62) and d (1/62) tie, b first
    assert [h["id"] for h in fused] == ["c", "a", "b"]


def test_tokens_match_codes_however_they_are_written():
    assert set(keywords.tokens("EN 12184")) <= set(keywords.tokens("conforms to EN12184"))
    assert "455-a265-s092-x31" in keywords.tokens("Item 455-A265-S092-X31")
    assert "199/4" in keywords.tokens("article 942 199/4")
    assert keywords.tokens("Which gloves protect against viruses?") == ["glove", "protect", "against", "virus"]


def test_bm25_weights_level_off_and_favour_short_chunks():
    (i1, v1), (i2, v2), (i3, v3) = keywords.doc_vectors(
        ["black glove", "black black black black glove", "black " + "nitrile powder free " * 10])
    w = {i: v for i, v in zip(i1, v1)}[keywords.index_of("black")]
    w4 = {i: v for i, v in zip(i2, v2)}[keywords.index_of("black")]
    w_long = {i: v for i, v in zip(i3, v3)}[keywords.index_of("black")]
    assert w < w4 < 4 * w            # more occurrences count, but level off
    assert w_long < w                # the same word counts less in a long chunk


def test_keyword_and_hybrid_search_end_to_end_in_memory(monkeypatch):
    from qdrant_client import QdrantClient

    chunks = [Chunk("fixed", "A", 1, "nitrile glove article 942 199/4, colour purple", "[A | page 1]"),
              Chunk("fixed", "B", 1, "nitrile glove article 942 188/2, colour blue", "[B | page 1]"),
              Chunk("fixed", "C", 1, "power wheelchair, maximum speed 10 km/h", "[C | page 1]")]
    monkeypatch.setattr("product_assistant.search.pipeline.all_chunks", lambda strategy: chunks)
    client, embedder = QdrantClient(":memory:"), WordCountEmbedder()
    build(client, embedder, ["fixed"])
    assert search(client, embedder, "fixed", "What is article 942 199/4?", 1, "bm25")[0]["doc"] == "A"
    assert search(client, embedder, "fixed", "What is article 942 199/4?", 1, "hybrid")[0]["doc"] == "A"
    assert search(client, embedder, "fixed", "the and of?", 3, "bm25") == []   # only stopwords


def test_strategy_spec_names_the_method():
    assert parse_part("structure") == ("structure", "dense")
    assert parse_part("records:bm25") == ("records", "bm25")


def test_rerank_reorders_the_pool_and_keeps_k():
    from product_assistant.search.reranker import WordOverlapReranker, rerank

    hits = [{"id": "a", "context": "[A]", "text": "nitrile glove, blue"},
            {"id": "b", "context": "[B]", "text": "wheelchair seat height 450 mm"},
            {"id": "c", "context": "[C]", "text": "nitrile glove colour black"}]
    top = rerank(WordOverlapReranker(), "which nitrile glove is black", hits, 2)
    assert [h["id"] for h in top] == ["c", "a"]


def test_retrieve_with_rerank_end_to_end_in_memory(monkeypatch):
    from qdrant_client import QdrantClient
    from product_assistant.search.reranker import WordOverlapReranker
    from product_assistant.search.pipeline import retrieve

    chunks = [Chunk("fixed", d, 1, t, f"[{d} | page 1]", {"n": i}) for i, (d, t) in enumerate(
        [("A", "nitrile glove colour blue"), ("B", "nitrile glove colour black, powder free"),
         ("C", "power wheelchair, maximum speed 10 km/h")])]
    monkeypatch.setattr("product_assistant.search.pipeline.all_chunks", lambda strategy: chunks)
    client, embedder = QdrantClient(":memory:"), WordCountEmbedder()
    build(client, embedder, ["fixed"])
    hits = retrieve(client, embedder, "fixed:hybrid/rerank", "Which glove is black?", 1, WordOverlapReranker())
    assert len(hits) == 1 and hits[0]["doc"] == "B" and "rerank" in hits[0]


def test_router_filters_only_on_names_unique_to_one_document():
    from product_assistant.search.router import Router

    texts = {"Karma": "Flexx wheelchair, KM-BT10, user weight 250 kg, blue frame",
             "RS Pro": "Disposable blue nitrile gloves, item 455-A265-S092-X31",
             "Ansell": "Microflex 92-134 disposable nitrile glove, item 92134110"}
    names = {"Karma": ["Flexx", "KM-BT10"], "RS Pro": ["Disposable Blue Nitrile Gloves", "455-A265-S092-X31"],
             "Ansell": ["MICROFLEX 92-134", "92134110"]}
    router = Router(names, texts)
    assert router.route("What seat height does the Flexx have?") == ["Karma"]
    assert router.route("What is item 92134110?") == ["Ansell"]
    assert router.route("Which disposable glove is blue?") is None   # blue, disposable: in two documents
    assert router.route("Which glove is black?") is None
    assert sorted(router.route("Compare the KM-BT10 with the Microflex 92-134")) == ["Ansell", "Karma"]


def test_filter_keeps_search_inside_the_named_documents(monkeypatch):
    from qdrant_client import QdrantClient

    chunks = [Chunk("fixed", d, 1, t, f"[{d} | page 1]", {"n": i}) for i, (d, t) in enumerate(
        [("A", "glove colour black"), ("B", "glove colour black, very black")])]
    monkeypatch.setattr("product_assistant.search.pipeline.all_chunks", lambda strategy: chunks)
    client, embedder = QdrantClient(":memory:"), WordCountEmbedder()
    build(client, embedder, ["fixed"])
    for method in ("dense", "bm25", "hybrid"):
        hits = search(client, embedder, "fixed", "black glove", 5, method, docs=["A"])
        assert [h["doc"] for h in hits] == ["A"], method


def test_diversify_lets_another_product_past_variants_of_one():
    from product_assistant.search.pipeline import diversify

    def rec(i, product, score):
        return {"id": i, "doc": "Karma", "page": 3, "meta": {"product": product}, "text": product, "rerank": score}

    hits = [rec("t1", "Flexx Tall", 9.0), rec("t2", "Flexx Tall", 8.9), rec("t3", "Flexx Tall", 8.8),
            rec("f1", "Flexx", 8.0), rec("x1", "AGILE", -6.0)]
    assert [h["id"] for h in diversify(hits, 3)] == ["t1", "f1", "t2"]   # irrelevant AGILE stays out
    assert [h["id"] for h in diversify(hits, 2, lam=1.0)] == ["t1", "t2"]   # relevance only
    assert diversify([], 3) == []


def test_diversify_does_not_treat_records_of_different_products_as_copies():
    from product_assistant.search.pipeline import diversify

    hits = [{"id": "r", "doc": "RS Pro", "page": None, "meta": {"product": "Blue"}, "text": "shelf life years: 3", "rerank": 7.0},
            {"id": "r2", "doc": "RS Pro", "page": 2, "meta": {"n": 1}, "text": "shelf life of 3 years", "rerank": 6.5},
            {"id": "h", "doc": "Hartmann", "page": None, "meta": {"product": "Peha"}, "text": "shelf life years: 3", "rerank": 6.0},
            {"id": "a", "doc": "Ansell", "page": 2, "meta": {"n": 3}, "text": "patents pending", "rerank": -4.0}]
    assert [h["id"] for h in diversify(hits, 3)] == ["r", "r2", "h"]


def test_router_finds_the_product_named_exactly_longest_name_wins():
    from product_assistant.search.router import Router

    products = {"Karma": ["Flexx", "Flexx Tall", "Ergo Lite", "Ergo Lite 2", "Ergo Lite 2 Tall", "SME"]}
    router = Router({"Karma": []}, {"Karma": ""}, products)
    assert router.products("What seat height does the Flexx wheelchair have?") == [("Karma", "Flexx")]
    assert router.products("And the Flexx Tall?") == [("Karma", "Flexx Tall")]
    assert router.products("Total mass of the Ergo Lite 2 Tall with a 410 mm seat?") == [("Karma", "Ergo Lite 2 Tall")]
    assert router.products("Which gloves are flexible?") == []          # whole words only


def test_named_product_comes_first_end_to_end(monkeypatch):
    from qdrant_client import QdrantClient
    from product_assistant.search.pipeline import retrieve
    from product_assistant.search.router import Router

    chunks = [Chunk("records", "Karma", 3, f"{p}, seat height {h} mm", f"[Karma | {p}]", {"n": i, "product": p})
              for i, (p, h) in enumerate([("Flexx Tall", "460-530"), ("Flexx HD", "460-530"), ("Flexx", "390-530")])]
    monkeypatch.setattr("product_assistant.search.pipeline.all_chunks", lambda strategy: chunks)
    client, embedder = QdrantClient(":memory:"), WordCountEmbedder()
    build(client, embedder, ["records"])
    router = Router({"Karma": []}, {"Karma": ""}, {"Karma": ["Flexx", "Flexx Tall", "Flexx HD"]})
    hits = retrieve(client, embedder, "records:hybrid/product", "What seat height does the Flexx have?", 2, None, router)
    assert hits[0]["meta"]["product"] == "Flexx" and hits[0]["named"] == "Flexx" and len(hits) == 2


def test_several_right_documents_count_only_when_all_have_shown_up():
    from product_assistant.evaluate.retrieval import first_full_rank

    q = {"doc": ["Hartmann", "RS Pro"], "evidence": [["3 years"]]}
    ranked = [chunk("RS Pro", "shelf life: 3 years"), chunk("Ansell", "3 years"), chunk("Hartmann", "3 years")]
    assert first_full_rank(ranked, q) == 3
    assert first_full_rank(ranked[:2], q) is None

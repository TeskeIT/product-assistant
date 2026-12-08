"""Regression tests for the full hybrid pipeline on the three glove PDFs.

Each test runs, without any model:
    rules (extract_pdf_product) -> recorded prose answer (llm_extract.merge)
    -> recorded table answer (llm_tables.merge_tables) -> evaluate/extraction.py
The recorded answers are real gemma4:12b output (tests/fixtures/). So these tests
guard OUR code: parsers, checks, merging and scoring. Whether the MODEL still answers
this well is a separate question, answered by a real run (see tools/save_fixtures.py).

Baselines (2026-12-03; product name, manufacturer and colour are scored once as product
facts, not once per size, and answer keys may list accepted alternatives):
    Hartmann   45/45 per-size values, 15/15 product facts, 0 conflicts between rules and LLM
    SW         40/40 per-size values, 10/11 product facts (standards list differs from the key)
    Ansell     47/48 per-size values (XXL boxes per case left empty, flagged), 10/11 facts
    RS Pro     23/24 per-size values (variants created from the LLM's rows), 8/11 facts
"""

import json
from pathlib import Path

import pytest

from product_assistant.evaluate.extraction import evaluate_gloves, evaluate_product_facts
from product_assistant.extract.pdf_product import build_product
from product_assistant.extract.llm_prose import ProseFacts, merge
from product_assistant.text import page_texts
from product_assistant.extract.llm_tables import TableFacts, merge_tables

PROJECT = Path(__file__).resolve().parent.parent
RAW = PROJECT / "data" / "raw"
KEYS = PROJECT / "answer_keys"
FIXTURES = Path(__file__).resolve().parent / "fixtures"

DOCUMENTS = {
    # PDF stem: (answer key, min per-size values correct, min product facts correct, max conflicts)
    "Hartmann Peha-soft nitrile fino": ("hartmann_peha_soft_nitrile_fino", 45, 15, 0),
    "SW EcoTek PF-95BK glove": ("sw_ecotek_pf_95bk", 40, 10, 0),
    "Ansell Microflex 92-134 glove": ("ansell_microflex_92_134", 47, 10, 0),
    # Unseen until 2026-12-04: first scored 0/24 per-size values (the hybrid step could not
    # create variants), 7/9 prose facts; the fixes for that are guarded here.
    "RS Pro 455-A265 nitrile gloves": ("rs_pro_455_a265", 23, 8, 0),
}


# gemma gives the RS Pro manufacturer as "detectamet.global" (the web address), not the company
MIN_PROSE = {"RS Pro 455-A265 nitrile gloves": 8}


def run_pipeline(stem: str):
    pdf = RAW / f"{stem}.pdf"
    fixture = json.loads((FIXTURES / (stem.lower().replace(" ", "_").replace("-", "_") + ".json"))
                         .read_text(encoding="utf-8"))
    pages = page_texts(pdf)
    product = build_product(pdf)
    merge(product, ProseFacts.model_validate(fixture["prose"]), pages, pdf.name, fallback_name=stem)
    counts = merge_tables(product, TableFacts.model_validate(fixture["tables"]), pages, pdf.name)
    return product, counts


@pytest.mark.parametrize("stem", DOCUMENTS)
def test_hybrid_pipeline(stem):
    if not (RAW / f"{stem}.pdf").exists():
        pytest.skip("PDF not present (data/ is not in Git)")
    key_name, min_fields, min_facts, max_conflicts = DOCUMENTS[stem]
    key = json.loads((KEYS / f"{key_name}.json").read_text(encoding="utf-8"))

    product, counts = run_pipeline(stem)
    products = [product.model_dump(mode="json", exclude_defaults=True)]
    gloves = evaluate_gloves(products, key)
    facts = evaluate_product_facts(products, key)

    assert gloves["variants_found"] == gloves["variants_expected"]
    assert gloves["extra"] == 0
    assert gloves["correct"] >= min_fields, f"per-size values dropped: {gloves['correct']}/{gloves['total']}"
    assert facts["correct"] >= min_facts, f"product facts dropped: {facts['correct']}/{facts['total']}"
    assert facts["prose_total"] == 9 and facts["prose_correct"] >= MIN_PROSE.get(stem, 9), \
        f"prose facts dropped: {facts['prose_correct']}/{facts['prose_total']}"
    assert counts["conflict"] <= max_conflicts


def test_ansell_misread_packaging_is_not_stored():
    """The model read '900 gloves per case' as 900 boxes per case: it must never be stored."""
    stem = "Ansell Microflex 92-134 glove"
    if not (RAW / f"{stem}.pdf").exists():
        pytest.skip("PDF not present")
    product, counts = run_pipeline(stem)
    xxl = next(v for v in product.variants if v.options.get("size") == "XXL")
    assert all(not (m.name == "boxes_per_case" and m.value == 900) for m in xxl.measurements)
    assert counts["outlier"] >= 1


def test_sw_regulations_are_not_standards():
    stem = "SW EcoTek PF-95BK glove"
    if not (RAW / f"{stem}.pdf").exists():
        pytest.skip("PDF not present")
    product, _ = run_pipeline(stem)
    standards = [a.text for a in product.attributes if a.name == "standard"]
    assert standards, "the LLM should have added the standards"
    assert not any(s.upper().startswith(("REACH", "EU ", "FDA")) for s in standards)


def test_unsupported_prose_values_are_rejected():
    """SW device class from 'CAT III' and Ansell powder-free from 'Non Latex' must stay out."""
    cases = {"SW EcoTek PF-95BK glove": "medical_device_class",
             "Ansell Microflex 92-134 glove": "powder_free"}
    for stem, field in cases.items():
        if not (RAW / f"{stem}.pdf").exists():
            pytest.skip("PDF not present")
        product, _ = run_pipeline(stem)
        assert not any(a.name == field for a in product.attributes), f"{stem}: {field} was stored"

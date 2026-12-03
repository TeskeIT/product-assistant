"""Regression tests for the full hybrid pipeline on the three glove PDFs.

Each test runs, without any model:
    rules (extract_pdf_product) -> recorded prose answer (llm_extract.merge)
    -> recorded table answer (llm_tables.merge_tables) -> evaluate.py
The recorded answers are real gemma4:12b output (tests/fixtures/). So these tests
guard OUR code: parsers, checks, merging and scoring. Whether the MODEL still answers
this well is a separate question, answered by a real run (see tools/save_fixtures.py).

Baselines (2026-12-03):
    Hartmann   60/60 glove fields, 9/9 prose facts, 0 conflicts between rules and LLM
    SW         50/55 glove fields (the brand is only in the logo), 9/9 prose facts
    Ansell     65/66 glove fields (XXL boxes per case left empty, flagged), 9/9 prose facts
"""

import json
from pathlib import Path

import pytest

from evaluate import evaluate_gloves, evaluate_product_facts
from extract_pdf_product import build_product
from llm_extract import ProseFacts, merge, page_texts
from llm_tables import TableFacts, merge_tables

PROJECT = Path(__file__).resolve().parent.parent
RAW = PROJECT / "data" / "raw"
KEYS = PROJECT / "answer_keys"
FIXTURES = Path(__file__).resolve().parent / "fixtures"

DOCUMENTS = {
    # PDF stem: (answer key, min glove fields correct, max conflicts)
    "Hartmann Peha-soft nitrile fino": ("hartmann_peha_soft_nitrile_fino", 60, 0),
    "SW EcoTek PF-95BK glove": ("sw_ecotek_pf_95bk", 50, 0),
    "Ansell Microflex 92-134 glove": ("ansell_microflex_92_134", 65, 0),
}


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
    key_name, min_fields, max_conflicts = DOCUMENTS[stem]
    key = json.loads((KEYS / f"{key_name}.json").read_text(encoding="utf-8"))

    product, counts = run_pipeline(stem)
    products = [product.model_dump(mode="json", exclude_defaults=True)]
    gloves = evaluate_gloves(products, key)
    facts = evaluate_product_facts(products, key)

    assert gloves["variants_found"] == gloves["variants_expected"]
    assert gloves["extra"] == 0
    assert gloves["correct"] >= min_fields, f"glove fields dropped: {gloves['correct']}/{gloves['total']}"
    assert facts["prose_correct"] == facts["prose_total"] == 9, \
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

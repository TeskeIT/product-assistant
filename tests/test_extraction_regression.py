"""Regression tests: the extraction scores must never drop below today's baseline.

Each test runs a full extraction in memory and scores it with evaluate/extraction.py.
If a change to any parser breaks something, the matching test fails and the
printed evaluation report (shown by pytest on failure) says exactly what.

Baselines (2026-12-02):
    Excel gloves         144/144 fields, duplicate flagged, no discontinued items
    Excel wheelchairs     21/21 fields (value and kind)
    Hartmann PDF          50/50 table fields per variant, 6/6 table facts
                          (prose facts are Stage 7 and not part of this baseline)

Run with:  uv run pytest
"""

import json
from pathlib import Path

import pytest

from product_assistant.evaluate.extraction import (evaluate_gloves, evaluate_product_facts,
                                                   evaluate_wheelchairs, validate_key)
from product_assistant.extract.excel_rows import read_rows, read_transposed
from product_assistant.extract.excel import GLOVES_MAP, WHEELCHAIRS_MAP, build_products
from product_assistant.extract.pdf_product import build_product
from tools.make_messy_catalogue import main as make_catalogue

PROJECT = Path(__file__).resolve().parent.parent
HARTMANN_PDF = PROJECT / "data" / "raw" / "Hartmann Peha-soft nitrile fino.pdf"
HARTMANN_KEY = PROJECT / "answer_keys" / "hartmann_peha_soft_nitrile_fino.json"


def as_dicts(products) -> list[dict]:
    """Same shape as the JSON files the extractors write."""
    return [p.model_dump(mode="json", exclude_defaults=True) for p in products]


@pytest.fixture(scope="module")
def catalogue(tmp_path_factory) -> tuple[Path, dict]:
    """A freshly generated messy catalogue and its answer key."""
    out = tmp_path_factory.mktemp("synthetic")
    make_catalogue(out)
    key = json.loads((out / "messy_catalogue_answer_key.json").read_text(encoding="utf-8"))
    return out / "messy_catalogue.xlsx", key


def test_excel_gloves(catalogue):
    xlsx, key = catalogue
    rows, _, _ = read_rows(xlsx, "Gloves")
    products = as_dicts(build_products(rows, xlsx.name, "Gloves", GLOVES_MAP))

    score = evaluate_gloves(products, key)

    assert score["variants_found"] == score["variants_expected"] == 16
    assert score["extra"] == 0
    assert score["correct"] >= 144, f"field accuracy dropped: {score['correct']}/{score['total']}"
    assert score["duplicate_flagged"]
    assert not score["discontinued_leaked"]


def test_excel_wheelchairs(catalogue):
    xlsx, key = catalogue
    rows, _ = read_transposed(xlsx, "Wheelchairs")
    products = as_dicts(build_products(rows, xlsx.name, "Wheelchairs", WHEELCHAIRS_MAP))

    score = evaluate_wheelchairs(products, key)

    assert score["models_found"] == 3
    assert score["correct"] >= 21, f"field accuracy dropped: {score['correct']}/{score['total']}"


@pytest.mark.skipif(not HARTMANN_PDF.exists(), reason="Hartmann PDF not present (data/ is not in Git)")
def test_hartmann_pdf():
    key = json.loads(HARTMANN_KEY.read_text(encoding="utf-8"))
    products = as_dicts([build_product(HARTMANN_PDF)])

    variants = evaluate_gloves(products, key)
    facts = evaluate_product_facts(products, key)

    assert variants["variants_found"] == 5
    # 9 per-size fields x 5 sizes; name, manufacturer and colour are scored once as product facts
    assert variants["table_correct"] >= 45, \
        f"table fields dropped: {variants['table_correct']}/{variants['table_total']}"
    assert facts["table_correct"] >= 6, \
        f"table facts dropped: {facts['table_correct']}/{facts['table_total']}"


@pytest.mark.parametrize("key_path", sorted((PROJECT / "answer_keys").glob("*.json")),
                         ids=lambda p: p.name)
def test_answer_keys_are_valid(key_path):
    """Every hand-made answer key must pass validation (numbers are numbers, etc.)."""
    key = json.loads(key_path.read_text(encoding="utf-8"))
    assert validate_key(key) == []


def test_product_fact_not_stated_is_correct_when_left_empty():
    """A null in the key means 'not stated'; leaving it empty is then the right answer."""
    key = {"product": {"product": "X", "colour": None, "material": "nitrile"}}
    products = [{"name": "X", "manufacturer": "m", "attributes": []}]
    score = evaluate_product_facts(products, key)
    assert score["prose_correct"] == 1   # colour: correctly empty
    assert score["prose_total"] == 2     # material: missing, so wrong


def test_alternatives_in_answer_keys():
    """A key may list values the document supports equally well; any one of them counts."""
    from product_assistant.evaluate.extraction import fact_matches, glove_matches, validate_key
    assert fact_matches(["PowerForm PF-95BK", "PF-95BK"], "pf-95bk")
    assert not fact_matches(["PowerForm PF-95BK", "PF-95BK"], "SW EcoTek PF-95BK glove")
    assert glove_matches([240, 242], 242.0, "length_mm")
    assert validate_key({"product": {"product": ["only one"]}})          # a list needs 2+ values
    assert validate_key({"active_glove_variants": [{"length_mm": ["240"]}]})  # numbers, not text
    assert not validate_key({"product": {"manufacturer": ["A", "B"]}})

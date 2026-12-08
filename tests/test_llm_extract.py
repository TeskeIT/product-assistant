"""Tests for llm_extract that need no model: a fake LLM returns canned answers.

They check the parts we own: retries, quote verification, loop detection,
and merging facts and review problems into the product.
"""

import json

import pytest

from product_assistant.extract.llm_prose import (EXTRACT_PROMPT, MAX_PROBLEMS, ProseFacts, Review,
                                                 add_review, merge, unsupported_reason)
from product_assistant.llm import EmptyAnswer, ask, find_loop
from product_assistant.text import normalise, quote_found
from product_assistant.schema import Product

PAGES = [
    "Peha-soft® nitrile fino\n• powder-free examination glove, for single use; non sterile; made of synthetic nitrile; "
    "purple-coloured;\nlatex-free\n• to be worn left and right\n• medical product class I and "
    "personal protective equipment (PPE) categories III\nEU directive 93/42/EEC for medical de-\nvices",
    "• material:\nsynthetic nitrile rubber\n• colour:\npurple\n• form:\nto be worn left or right",
    "shelf life:\n3 years\nPAUL HARTMANN AG",
]


def fact(value, quote, page):
    return {"quote": quote, "page": page, "value": value}


GOOD = {
    "manufacturer": fact("PAUL HARTMANN AG", "PAUL HARTMANN AG", 3),
    "product_name": fact("Peha-soft® nitrile fino", "Peha-soft® nitrile fino", 1),
    "material": fact("synthetic nitrile rubber", "synthetic nitrile rubber", 2),
    "colour": fact("purple", "colour: purple", 2),          # line break in the PDF, space in the quote
    "powder_free": fact(True, "powder-free examination glove", 1),
    "latex_free": fact(True, "latex-free", 1),
    "sterile": fact(False, "non sterile", 1),
    "medical_device_class": fact("I", "medical product class I", 1),
    "ppe_category": fact("III", "personal protective equipment (PPE) categories III", 1),
    "shelf_life_years": fact(3, "shelf life: 3 years", 1),  # wrong page: really page 3
}


def problem(kind, text, quote, page, other_quote=None, other_page=None, severity="major"):
    return {"quote": quote, "page": page, "other_quote": other_quote, "other_page": other_page,
            "kind": kind, "severity": severity, "problem": text}


def fake_llm(*answers):
    """Returns the given answers one by one; an Exception in the list is raised instead."""
    replies = iter(answers)

    def call(system, user, schema):
        a = next(replies)
        if isinstance(a, Exception):
            raise a
        return a
    return call


def test_quote_check_ignores_hyphens_inside_words():
    pages = ["Peha-soft nitrile fino, powder-free, non-\nsterile", "manufac-\nture"]
    for quote in ("non-sterile", "nonsterile", "Powder-free", "powderfree"):
        assert quote_found(quote, pages, 1) == 1, quote
    assert quote_found("manufacture", pages, 2) == 2
    assert quote_found("manufac-ture", pages, 2) == 2
    # ranges keep their meaning: digits are not joined
    assert normalise("360 - 410") == "360 - 410"


def test_page_text_keeps_real_hyphens(tmp_path):
    import pymupdf
    from product_assistant.text import page_texts
    pdf = tmp_path / "t.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Peha-soft nitrile fino, powder-free, non-\nsterile")
    doc.save(pdf)
    assert "non-sterile" in page_texts(pdf)[0]


def test_quote_check_ignores_case_and_line_breaks():
    assert quote_found("Colour: Purple", PAGES, 2) == 2
    assert quote_found("shelf life: 3 years", PAGES, 1) == 3   # found, on another page
    assert quote_found("sterile, latex free gloves", PAGES, 1) is None  # not in the document
    assert normalise("a\n  b – c") == "a b - c"


def test_retry_after_invalid_json():
    facts, attempts, _ = ask(fake_llm("this is not json", json.dumps(GOOD)),
                             ProseFacts, EXTRACT_PROMPT, "doc")
    assert attempts == 2
    assert facts.latex_free.value is True


def test_retry_after_empty_answer():
    call = fake_llm(EmptyAnswer("done_reason='length'"), json.dumps(GOOD))
    _, attempts, _ = ask(call, ProseFacts, EXTRACT_PROMPT, "doc")
    assert attempts == 2


def test_gives_up_after_three_bad_answers():
    with pytest.raises(RuntimeError):
        ask(fake_llm("{}", "{}", "{}"), ProseFacts, EXTRACT_PROMPT, "doc")


def test_loop_detection():
    stuck = "start\n" + "* Wait, the prompt says problems may use general knowledge.\n* I'll add the problems.\n" * 30
    line, count = find_loop(stuck)
    assert count == 30 and "Wait, the prompt says" in line
    assert find_loop("a normal line of thinking\nanother different line\n") is None


def test_merge_verifies_quotes_and_flags_invented_ones():
    answer = dict(GOOD, material=fact("latex", "made of natural latex", 1))  # invented
    facts = ProseFacts.model_validate(answer)
    product = Product(manufacturer="unknown", name="Peha-soft nitrile fino",
                      issues=[{"severity": "warning", "message":
                               "Manufacturer is not in any table; needs prose extraction (Stage 7)"}])

    counts = merge(product, facts, PAGES, "test.pdf")

    assert product.manufacturer == "PAUL HARTMANN AG"
    assert not any("Manufacturer is not in any table" in i.message for i in product.issues)
    # The invented "latex" IS in its own quote (support check passes), but that quote is
    # not in the document (existence check fails): the two checks complement each other.
    assert counts == {"stated": 10, "verified": 9, "unverified": 1, "unsupported": 0,
                      "not_stated": 0}
    messages = [i.message for i in product.issues]
    assert any("material: quote not found" in m for m in messages)
    assert any("shelf_life_years: quote is on page 3" in m for m in messages)
    attrs = {a.name: a for a in product.attributes}
    assert attrs["latex_free"].text == "true"
    assert attrs["sterile"].text == "false"
    assert attrs["shelf_life_years"].value == 3
    assert attrs["shelf_life_years"].source.page == 3  # corrected to where the quote really is


def test_review_verifies_quotes_and_drops_duplicates():
    review = Review.model_validate({"problems": [
        problem("outdated_reference", "Directive 93/42/EEC was replaced by Regulation (EU) 2017/745.",
                "EU directive 93/42/EEC for medical devices", 1),   # hyphen across a line: still found
        problem("contradiction", "Page 1 says 'left and right' but page 2 says 'left or right'.",
                "to be worn left and right", 1, "to be worn left or right", 2, severity="minor"),
        problem("outdated_reference", "Directive 93/42/EEC was replaced by Regulation (EU) 2017/745.",
                "EU directive 93/42/EEC", 1),                        # duplicate
        problem("other", "The document says the gloves are sterile.", "sterile gloves", 1),  # invented
    ]})
    product = Product(manufacturer="x", name="y")

    counts = add_review(product, review, PAGES, "test.pdf", "fake-model")

    assert counts == {"problems": 3, "major": 2, "minor": 1, "verified": 2, "unverified": 1}
    minor = [i for i in product.issues if "left or right" in i.message]
    assert minor and minor[0].severity == "info" and "minor contradiction" in minor[0].message
    assert any("sterile" in i.message and "quote not found" in i.message for i in product.issues)
    assert not any("hit its limit" in i.message for i in product.issues)


def test_review_limit_is_enforced_and_reported():
    too_many = [problem("other", f"p{i}", "latex-free", 1) for i in range(MAX_PROBLEMS + 1)]
    with pytest.raises(ValueError):
        Review.model_validate({"problems": too_many})

    full = Review.model_validate(
        {"problems": [problem("other", f"p{i}", "latex-free", 1) for i in range(MAX_PROBLEMS)]})
    product = Product(manufacturer="x", name="y")
    add_review(product, full, PAGES, "test.pdf", "fake-model")
    assert any(f"hit its limit of {MAX_PROBLEMS}" in i.message for i in product.issues)


def test_empty_other_quote_counts_as_none():
    review = Review.model_validate({"problems": [
        problem("outdated_reference", "Directive replaced.", "EU directive 93/42/EEC", 1,
                other_quote="", other_page=0)]})
    product = Product(manufacturer="x", name="y")
    counts = add_review(product, review, PAGES, "test.pdf", "fake-model")
    assert counts["verified"] == 1


def test_failed_review_still_saves_the_extraction(tmp_path, monkeypatch):
    from product_assistant.extract import llm_prose as llm_extract
    from pathlib import Path
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "extracted").mkdir(parents=True)
    (tmp_path / "data" / "extracted" / "doc.products.json").write_text(
        json.dumps([{"manufacturer": "unknown", "name": "Peha-soft nitrile fino"}]), encoding="utf-8")
    monkeypatch.setattr(llm_extract, "page_texts", lambda path: PAGES)

    # Extraction succeeds; the review fails three times (cut off, like the real run).
    call = fake_llm(json.dumps(GOOD), "{\"problems\": [", EmptyAnswer("length"), EmptyAnswer("length"))
    out = llm_extract.main(Path("doc.pdf"), "fake-model", call=call)

    saved = json.loads(out.read_text(encoding="utf-8"))[0]
    assert saved["manufacturer"] == "PAUL HARTMANN AG"
    assert any("review] failed" in i["message"] for i in saved["issues"])


# --- Support check: the three real errors from the unseen SW and Ansell documents

@pytest.mark.parametrize(("name", "value", "quote"), [
    ("latex_free", True, "Nitrile"),                                            # SW
    ("medical_device_class", "III", "CAT III Complex Design"),                  # SW: a PPE category
    ("powder_free", True, "Ansell Non Latex Medical Examination Glove"),        # Ansell
])
def test_support_check_rejects_quotes_that_do_not_state_the_fact(name, value, quote):
    assert unsupported_reason(name, value, quote) is not None


@pytest.mark.parametrize(("name", "value", "quote"), [  # real Hartmann answers must pass
    ("manufacturer", "PAUL HARTMANN AG", "This document is the property of PAUL HARTMANN AG."),
    ("material", "synthetic nitrile rubber", "material: synthetic nitrile rubber"),
    ("colour", "purple", "colour: purple"),
    ("powder_free", True, "Powder-free, latex-free (nitrile)"),
    ("latex_free", True, "Powder-free, latex-free (nitrile)"),
    ("sterile", False, "non sterile"),
    ("medical_device_class", "I", "medical product class I"),
    ("ppe_category", "III", "personal protective equipment (PPE) categories III"),
    ("ppe_category", "III", "CAT III Complex Design"),                          # SW: correct here
    ("shelf_life_years", 3.0, "shelf life: 3 years"),
    ("latex_free", True, "Ansell Non Latex Medical Examination Glove"),         # Ansell: correct
    ("product_name", "PowerForm® PF-95BK", "PowerForm® PF-95BK"),
])
def test_support_check_accepts_real_evidence(name, value, quote):
    assert unsupported_reason(name, value, quote) is None


def test_product_name_replaces_only_a_file_name_fallback():
    facts = ProseFacts.model_validate(GOOD)

    from_file = Product(manufacturer="unknown", name="Hartmann data sheet")
    merge(from_file, facts, PAGES, "t.pdf", fallback_name="Hartmann data sheet")
    assert from_file.name == "Peha-soft nitrile fino"          # trademark sign removed

    from_table = Product(manufacturer="unknown", name="Peha-soft nitrile fino (table)")
    merge(from_table, facts, PAGES, "t.pdf", fallback_name="Hartmann data sheet")
    assert from_table.name == "Peha-soft nitrile fino (table)"  # a table name wins
    assert any("product_name: the LLM read" in i.message for i in from_table.issues)


def test_product_name_drops_the_company():
    answer = dict(GOOD,
                  manufacturer=fact("Ansell Limited", "Ansell Limited", 2),
                  product_name=fact("Ansell MICROFLEX 92-134", "Ansell MICROFLEX 92-134", 1))
    pages = ["Ansell MICROFLEX 92-134", "Ansell Limited"] + PAGES
    product = Product(manufacturer="unknown", name="file stem")
    merge(product, ProseFacts.model_validate(answer), pages, "t.pdf", fallback_name="file stem")
    assert product.manufacturer == "Ansell Limited"
    assert product.name == "MICROFLEX 92-134"



# --- RS Pro: hyphenated negations and typographic quotes -------------------------

def test_non_sterile_supports_sterile_false():
    from product_assistant.extract.llm_prose import unsupported_reason
    assert unsupported_reason("sterile", False, "Powder Free, Online Single Chlorinated, Non-sterile") is None
    assert unsupported_reason("sterile", False, "Latex-free and Powder-free") is not None


def test_straight_and_curly_quotes_match():
    from product_assistant.text import quote_found
    pages = ["\u2022 Medium: Length 243mm (9.56\u201d), Width 85mm (3.34\u201d)"]
    assert quote_found('Medium: Length 243mm (9.56"), Width 85mm (3.34")', pages, 1) == 1

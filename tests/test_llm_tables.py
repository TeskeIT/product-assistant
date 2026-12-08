"""Tests for llm_tables that need no model: the checks and the merge rules."""

import pytest

from product_assistant.extract.llm_tables import (TableFacts, key, merge_tables, number_unsupported,
                                                  outlier_reason)
from product_assistant.schema import Measurement, Product, Variant

PAGES = [
    "Length (mm/inches) 240 / 9.5\nPalm Thickness (mm/mils) 0.07 / 2.8\n"
    "100 gloves per dispenser, 10 dispensers per case | 90 gloves per dispenser\n(Size XXL)\n"
    "EN 455 1-4, EN ISO 21420:2020",
]


def num(value, quote, page=1):
    return {"quote": quote, "page": page, "value": value}


NONE = {"quote": None, "page": None, "value": None}


def row(item, size, **fields):
    base = {"item_number": item, "size": size, "length_mm": NONE, "palm_width_mm": NONE,
            "palm_thickness_mm": NONE, "per_box": NONE, "boxes_per_case": NONE}
    base.update(fields)
    return base


@pytest.mark.parametrize(("field", "value", "quote"), [
    ("length_mm", 240, "Length (mm/inches) 240 / 9.5"),
    ("palm_thickness_mm", 0.07, "Palm Thickness (mm/mils) 0.07 / 2.8"),
    ("palm_thickness_mm", 0.13, "PALM 5.0mil 0.13mm"),
    ("per_box", 90, "90 gloves per dispenser (Size XXL)"),
    ("boxes_per_case", 10, "10 dispensers per case"),
    ("palm_thickness_mm", 0.07, "Palm Thickness 0,07 mm"),           # decimal comma
])
def test_supported_numbers(field, value, quote):
    assert number_unsupported(field, value, quote) is None


@pytest.mark.parametrize(("field", "value", "quote"), [
    ("length_mm", 241.3, 'LENGTH 9.5"'),          # converted by the model: not checkable
    ("length_mm", 240, "240 / 9.5"),              # number without its label
    ("palm_thickness_mm", 0.11, "Palm Thickness (mm/mils) 0.07 / 2.8"),  # wrong number
    ("boxes_per_case", 100, "100 gloves per dispenser"),                  # wrong label
])
def test_unsupported_numbers(field, value, quote):
    assert number_unsupported(field, value, quote) is not None


def test_item_numbers_match_without_spaces():
    assert key("942 197/4") == key("942197/4")


def make_product():
    return Product(manufacturer="Ansell Limited", name="MICROFLEX 92-134", variants=[
        Variant(key="92134080", item_number="92134080", options={"size": "M"},
                measurements=[Measurement(name="length", kind="exact", value=230, unit="mm",
                                          source={"file": "t.pdf"})]),
        Variant(key="92134110", item_number="92134110", options={"size": "XXL"}),
    ])


def test_merge_fills_gaps_keeps_rules_and_reports_conflicts():
    facts = TableFacts.model_validate({"variants": [
        row("92134080", "M",
            length_mm=num(240, "Length (mm/inches) 240 / 9.5"),             # rules say 230: conflict
            palm_thickness_mm=num(0.07, "Palm Thickness (mm/mils) 0.07 / 2.8")),
        row("92134110", "XXL",
            length_mm=num(240, "Length (mm/inches) 240 / 9.5"),             # gap: filled
            per_box=num(90, "90 gloves per dispenser (Size XXL)"),          # gap: filled
            boxes_per_case=num(10, "made-up 10 cases")),                    # quote not in doc
        row("99999999", "XL", length_mm=num(240, "Length (mm/inches) 240 / 9.5")),  # unknown item
    ], "standards": [
        {"quote": "EN 455 1-4, EN ISO 21420:2020", "page": 1, "code": "EN 455 1-4"},
        {"quote": "EN 455 1-4, EN ISO 21420:2020", "page": 1, "code": "EN ISO 21420:2020"},
        {"quote": "EN 455 1-4", "page": 1, "code": "ISO 9001"},              # code not in quote
    ]})
    product = make_product()

    counts = merge_tables(product, facts, PAGES, "t.pdf")

    assert counts == {"confirmed": 0, "filled": 3, "conflict": 1, "rejected": 1, "outlier": 0,
                      "unmatched": 1, "header_label": 0, "created": 0, "standards_added": 2,
                      "standards_rejected": 1}
    m = {mm.name: mm.value for mm in product.variants[0].measurements}
    assert m["length"] == 230                       # the rules' value is kept
    xxl = {mm.name: mm.value for mm in product.variants[1].measurements}
    assert xxl == {"length": 240, "per_box": 90}
    messages = [i.message for i in product.issues]
    assert any(msg.startswith("Conflict: 92134080 length") for msg in messages)
    assert any("not in the document" in msg for msg in messages)
    assert sorted(a.text for a in product.attributes if a.name == "standard") == \
        ["EN 455 1-4", "EN ISO 21420:2020"]


def test_outlier_reason():
    assert outlier_reason(900, [10, 10, 10, 10, 10]) is not None   # Ansell XXL misreading
    assert outlier_reason(90, [100, 100, 100, 100, 100]) is None    # a real XXL exception
    assert outlier_reason(900, [10]) is None                        # too few to compare


def test_implausible_value_is_not_stored():
    page = ["100 gloves per dispenser, 10 dispensers per case | 90 gloves per dispenser "
            "(Size XXL), 900 gloves per case (Size XXL)"]
    product = Product(manufacturer="x", name="y", variants=[
        Variant(key=i, item_number=i, options={"size": s})
        for i, s in [("1", "S"), ("2", "M"), ("3", "L"), ("4", "XXL")]])
    case = num(10, "10 dispensers per case")
    facts = TableFacts.model_validate({"variants": [
        row("1", "S", boxes_per_case=case), row("2", "M", boxes_per_case=case),
        row("3", "L", boxes_per_case=case),
        row("4", "XXL", boxes_per_case=num(900, "900 gloves per case (Size XXL)")),
    ], "standards": []})

    counts = merge_tables(product, facts, page, "t.pdf")

    assert counts["filled"] == 3 and counts["outlier"] == 1
    assert not product.variants[3].measurements
    assert any("implausible: 900 is 90x" in i.message for i in product.issues)


def test_regulations_are_not_standards():
    page = ["Reach EU 1907/2006 EU 2016/425 FDA 21 CFR 177.2600 EN ISO 21420:2020"]
    facts = TableFacts.model_validate({"variants": [], "standards": [
        {"quote": "Reach EU 1907/2006", "page": 1, "code": "REACH EU 1907/2006"},
        {"quote": "EU 2016/425", "page": 1, "code": "EU 2016/425"},
        {"quote": "FDA 21 CFR 177.2600", "page": 1, "code": "FDA 21 CFR 177.2600"},
        {"quote": "EN ISO 21420:2020", "page": 1, "code": "EN ISO 21420:2020"},
    ]})
    product = Product(manufacturer="x", name="y")
    counts = merge_tables(product, facts, page, "t.pdf")
    assert counts["standards_added"] == 1 and counts["standards_rejected"] == 3
    assert [a.text for a in product.attributes] == ["EN ISO 21420:2020"]


# --- Label only in the column header: accept the size's own table row -------------

from product_assistant.extract.llm_tables import row_unsupported

TABLE_PAGES = [
    "SIZING CHART\nITEM SIZE HAND SIZE PALM WIDTH\n"
    'N716882 S 6½ – 7 3.5" 89mm\nN716884 L 8½ – 9 4.3" 108mm\n',
    "Item Size Content Case\n942 195/4 XS 150 pieces 10\n",
]


@pytest.mark.parametrize(("field", "value", "quote", "item"), [
    ("palm_width_mm", 108, 'N716884 L 8½ – 9 4.3" 108mm', "N716884"),
    ("boxes_per_case", 10, "942 195/4 XS 150 pieces 10", "942195/4"),   # spaces differ
])
def test_row_with_item_number_and_header_label_is_accepted(field, value, quote, item):
    assert row_unsupported(field, value, quote, item, TABLE_PAGES, None) is None


@pytest.mark.parametrize(("field", "value", "quote", "item", "why"), [
    ("palm_width_mm", 89, '3.5" 89mm', "N716882", "no item number"),            # gemma's short quote
    ("palm_width_mm", 108, 'N716884 L 8½ – 9 4.3" 108mm', "N716882", "no item number"),  # another size's row
    ("boxes_per_case", 4, "942 195/4 XS 150 pieces 10", "942 195/4", "not in the row"),   # '4' is the item number
    ("palm_width_mm", 109, 'N716884 L 8½ – 9 4.3" 108mm', "N716884", "not in the row"),
    ("length_mm", 108, 'N716884 L 8½ – 9 4.3" 108mm', "N716884", "column header"),   # no 'length' on the page
])
def test_row_quote_is_rejected(field, value, quote, item, why):
    assert why in row_unsupported(field, value, quote, item, TABLE_PAGES, None)


def test_merge_fills_from_row_and_says_so():
    product = Product(manufacturer="SW", name="PF-95BK", variants=[
        Variant(key="N716884", item_number="N716884", options={"size": "L"})])
    facts = TableFacts.model_validate({"variants": [row(
        "N716884", "L", palm_width_mm=num(108, 'N716884 L 8½ – 9 4.3" 108mm'))], "standards": []})
    counts = merge_tables(product, facts, TABLE_PAGES, "sw.pdf")
    assert counts["filled"] == 1 and counts["header_label"] == 1
    assert any("column header" in i.message for i in product.issues)



# --- Variants created from the LLM's rows when the rules found none ---------------

from product_assistant.extract.llm_tables import STANDARD_CODE


def test_llm_rows_create_variants_only_when_the_rules_found_none_and_the_item_is_printed():
    pages = ["455-A265-S090-X31 Disposable Blue Nitrile Gloves Box of 100 Medium\n"
             "Medium: Length 243mm (9.56\u201d), Width 85mm (3.34\u201d)"]
    facts = TableFacts.model_validate({"variants": [
        row("455-A265-S090-X31", "Medium", length_mm=num(243, "Medium: Length 243mm")),
        row("455-A265-S999-X31", "Huge", length_mm=num(250, "Length 250mm")),   # not printed: invented
    ], "standards": []})
    product = Product(manufacturer="unknown", name="455-A265")
    counts = merge_tables(product, facts, pages, "rs.pdf")
    assert [(v.item_number, v.options) for v in product.variants] == [("455-A265-S090-X31", {"size": "M"})]
    assert counts["created"] == 1 and counts["unmatched"] == 1
    assert [m.value for m in product.variants[0].measurements] == [243]

    # with variants from the rules, the rules decide the list
    product = Product(manufacturer="unknown", name="x", variants=[Variant(key="A1", item_number="A1")])
    counts = merge_tables(product, facts, pages, "rs.pdf")
    assert counts["created"] == 0 and len(product.variants) == 1


@pytest.mark.parametrize(("code", "standard"), [
    ("BS EN 1186-9:2002", True), ("DIN EN ISO 374-1", True), ("EN 455", True), ("ASTM D6319-19", True),
    ("EU No. 10/2011", False), ("US FDA 21 CFR 177.2600", False), ("Reach EU 1907/2006", False),
])
def test_national_prefixes_are_standards_regulations_are_not(code, standard):
    assert bool(STANDARD_CODE.match(code)) is standard

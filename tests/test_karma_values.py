"""Tests for step 2 of the Karma catalogue: printed cell texts -> measurements
(extract/karma_values.py), one case per form found in the survey, and a regression on the PDF."""

from pathlib import Path

import pytest

from product_assistant.extract.karma_values import parse_cell, parse_wheels
from product_assistant.schema import SourceRef

SRC = SourceRef(file="karma.pdf")


def short(m):
    value = {"exact": lambda: m.value, "min": lambda: f">={m.value:g}", "max": lambda: f"<={m.value:g}",
             "range": lambda: f"{m.min:g}-{m.max:g}", "options": lambda: m.options}[m.kind.value]()
    return (m.name, value, m.unit, m.condition)


@pytest.mark.parametrize(("name", "text", "expected"), [
    ("seat_depth", "435", [("seat_depth", 435, "mm", None)]),
    ("footrest", "410 - 460", [("footrest", "410-460", "mm", None)]),
    ("armrest", "205 ~ 285", [("armrest", "205-285", "mm", None)]),
    ("seat_height", "495-515", [("seat_height", "495-515", "mm", None)]),
    ("backrest_angle", "(-5) - 15", [("backrest_angle", "-5-15", "°", None)]),
    ("total_mass", "Min. 10.5", [("total_mass", ">=10.5", "kg", None)]),
    ("length", "Min.1180 | Max.1230", [("length", "1180-1230", "mm", None)]),
    # printed conditions stay with their value, as printed
    ("total_mass", "9.9 (Q) 9.8 (F)", [("total_mass", 9.9, "kg", "Q"), ("total_mass", 9.8, "kg", "F")]),
    ("heaviest_part", "6.9 (14Q) 8.7 (14F)", [("heaviest_part", 6.9, "kg", "14Q"), ("heaviest_part", 8.7, "kg", "14F")]),
    ("heaviest_part", "10.2(14Q) 12.7 (14F)", [("heaviest_part", 10.2, "kg", "14Q"), ("heaviest_part", 12.7, "kg", "14F")]),
    ("heaviest_part", "8.5 / 8.9 (14Q) 10.6 / 11.0(14F)",
     [("heaviest_part", [8.5, 8.9], "kg", "14Q"), ("heaviest_part", [10.6, 11.0], "kg", "14F")]),
    ("folded_height", "640/660 (Q) 665/715 (F)",
     [("folded_height", [640, 660], "mm", "Q"), ("folded_height", [665, 715], "mm", "F")]),
    ("heaviest_part", "12.7 - 13.4 (14F) 10.0 - 10.7 (14Q)",
     [("heaviest_part", "12.7-13.4", "kg", "14F"), ("heaviest_part", "10-10.7", "kg", "14Q")]),
    ("total_mass", "15.9 - 16.7 Rear wheel 24 14.9 - 16.0 Rear wheel 14",
     [("total_mass", "15.9-16.7", "kg", "Rear wheel 24"), ("total_mass", "14.9-16", "kg", "Rear wheel 14")]),
    ("height", "955 / 1325 (with headrest)", [("height", 955, "mm", None), ("height", 1325, "mm", "with headrest")]),
    # a bare "/" or several values without a condition: kept as printed, with a note
    ("backrest_height", "430 / 510", [("backrest_height", [430, 510], "mm", None)]),
    ("seat_height", "435 485", [("seat_height", 435, "mm", None), ("seat_height", 485, "mm", None)]),
    ("total_mass", "10.4 | 11.6", [("total_mass", 10.4, "kg", None), ("total_mass", 11.6, "kg", None)]),
    # inch conversions in brackets are ignored, not read as the value (value_parser made 400 in of it)
    ("backrest_height", "400 (15.7 in)", [("backrest_height", 400, "mm", None)]),
    ("armrest", "220-270 (8.7 in~10.6 in)", [("armrest", "220-270", "mm", None)]),
    # the "(mm/in)" header on page 7
    ("seat_width", "340 / 14", [("seat_width", 340, "mm", None)]),
    ("seat_width", "16", [("seat_width", 406.4, "mm", None)]),
    ("seat_width", "560/610/ 660/710/760", [("seat_width", [560, 610, 660, 710, 760], "mm", None)]),
    ("seat_height", " | 500", [("seat_height", 500, "mm", None)]),
    ("leg_angle", "-", []),
])
def test_parse_cell(name, text, expected):
    parsed = parse_cell(name, text, SRC)
    assert parsed.problems == []
    assert [short(m) for m in parsed.measurements] == expected


@pytest.mark.parametrize(("text", "note"), [
    ("430 / 510", "does not say what it separates"),
    ("435 485", "without a stated condition"),
    ("400 (15.7 in)", "inch conversion"),
    ("16", "inches"),
])
def test_assumptions_are_noted(text, note):
    name = "seat_width" if text == "16" else "backrest_height"
    assert any(note in n for n in parse_cell(name, text, SRC).notes)


@pytest.mark.parametrize("text", ["8 14", "x", "abc", "12 kg?"])
def test_unreadable_cells_are_left_out_and_reported(text):
    parsed = parse_wheels(text, SRC) if text in ("8 14", "x") else parse_cell("total_mass", text, SRC)
    assert parsed.measurements == [] and parsed.problems


@pytest.mark.parametrize(("text", "caster", "wheel", "code"), [
    ("7 / 14", 7, 14, None),
    ("6 x 24", 6, 24, None),
    ("7/8 x 24", [7, 8], 24, None),
    ("6 / 7 x 20", [6, 7], 20, None),
    ("8 x Q24", 8, 24, "Q"),
    ("7 x F22", 7, 22, "F"),
    ("5 x 24Q", 5, 24, "Q"),
    ("7 / 8 x 24Q", [7, 8], 24, "Q"),
    ("Caster: 7/ 8 Rear wheel: 14 / 24", [7, 8], [14, 24], None),
    ("6 / 14 7 / 14", [6, 7], 14, None),
    ("7 x 16 | 7 x 22", 7, [16, 22], None),
    ('24"', None, 24, None),
])
def test_parse_wheels(text, caster, wheel, code):
    parsed = parse_wheels(text, SRC)
    assert parsed.problems == []
    got = {m.name: (m.options or m.value, m.condition) for m in parsed.measurements}
    assert got.get("caster_size", (None, None))[0] == caster
    assert got["rear_wheel_size"] == (wheel, code)


KARMA = Path(__file__).resolve().parent.parent / "data" / "raw" / "Karma Medical wheelchair specifications.pdf"


def test_karma_products_regression():
    if not KARMA.exists():
        pytest.skip("PDF not present (data/ is not in Git)")
    from product_assistant.extract.karma import build_products, read_karma

    rows, _ = read_karma(KARMA)
    products = build_products(rows, KARMA.name)
    warnings = [i.message for p in products for i in p.issues if i.severity == "warning"]
    assert len(products) == 33
    assert sum(len(p.variants) for p in products) == 169
    assert all(p.manufacturer == "unknown" for p in products)  # not in the document
    # the only unreadable cells are KM-5000's damaged caster cells
    assert [w for w in warnings if "could not read" in w] == [
        "KM-5000 #1: caster_wheel: could not read '8 14' in '8 14'; value left out",
        "KM-5000 #2: caster_wheel: could not read 'x' in 'x'; value left out"]
    km_bt10 = next(p for p in products if p.name == "KM-BT10").variants[0]
    length = next(m for m in km_bt10.measurements if m.name == "length")
    assert (length.min, length.max, length.source.printed_page) == (1180, 1230, "73")

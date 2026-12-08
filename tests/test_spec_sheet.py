"""Tests for reading label | value specification sheets (extract/spec_sheet.py), and a
regression on the Quickie Q6 Edge 3 sheet."""

import json
from pathlib import Path

import pytest

from product_assistant.extract.spec_sheet import FOOTNOTE_REF, condition_of, parse_row, tolerance
from product_assistant.schema import SourceRef

SRC = SourceRef(file="sheet.pdf")


@pytest.mark.parametrize(("raw", "label", "refs"), [
    ("Maximum Speed1", "Maximum Speed", "1"),
    ("Overall Size2, 6", "Overall Size", "2, 6"),
    ("Batteries3", "Batteries", "3"),
    ("Measured Sound Level (A-weighted)", None, None),   # no reference
])
def test_footnote_numbers_are_split_off_labels(raw, label, refs):
    m = FOOTNOTE_REF.match(raw)
    assert (m["label"], m["refs"]) == (label, refs) if label else m is None


@pytest.mark.parametrize(("note", "expected"), [
    ("This specification is subject to a variance of +10%, -5%.", (10, 5)),
    ("can be subject to a variance of (+ or -) 3%.", (3, 3)),
    ("Tolerance ±2 %", (2, 2)),
    ("Battery weight may vary based on manufacturer.", None),
])
def test_tolerance_from_footnote(note, expected):
    assert tolerance(note) == expected


@pytest.mark.parametrize(("line", "expected"), [
    ("Up to 4.5 mph (7.24 km/h) with iLevel®", "with iLevel®"),
    ("Up to 4 mph (6.4 km/h), only United Kingdom", "only United Kingdom"),
    ("2.7 in. (69 mm) at battery tray", "at battery tray"),
    ("20.5 in. (521 mm)", None),
    ("Less than 60 N", None),
])
def test_condition_is_what_is_left_after_the_quantities(line, expected):
    assert condition_of(line) == expected


def short(m):
    return (m.name, m.kind.value, m.value if m.kind.value != "text" else m.text, m.unit, m.condition)


def test_one_measurement_per_line_with_sub_labels_and_continuations():
    value = "Length: 32.23 in. (820 mm) without front riggings\nWidth: 24.4 in. (622 mm)\n28.9 in. (735 mm) with armrests"
    measurements, _ = parse_row("Overall Size", value, SRC)
    assert [short(m) for m in measurements] == [
        ("overall_size_length", "exact", 820, "mm", "without front riggings"),
        ("overall_size_width", "exact", 622, "mm", None),
        ("overall_size_width", "exact", 735, "mm", "with armrests"),   # continues "Width:"
    ]


@pytest.mark.parametrize(("label", "value"), [
    ("Class of Use", "B (Group 3)"),
    ("Drivetrain", "Two motor, Mid-wheel 6® drive"),
    ("Batteries", "Two 12-volt, deep-cycle NF-22 batteries"),
    ("Battery Charger", "8-amp, off-board"),
    ("Suspension", "SRS (Smooth Ride Suspension)"),
])
def test_numbers_without_a_unit_stay_text(label, value):
    measurements, _ = parse_row(label, value, SRC)
    assert [short(m) for m in measurements] == [(measurements[0].name, "text", value, None, None)]


def test_bounds_and_dual_units_keep_the_metric_value():
    measurements, _ = parse_row("Range", "Up to 19 miles (31 km)", SRC)
    assert [short(m) for m in measurements] == [("range", "max", 31, "km", None)]
    measurements, _ = parse_row("Component Weights",
                                "Total Mass of Power Chair: Less than 388.6 lbs. (176.3 kg) with Captain Seating", SRC)
    assert [short(m) for m in measurements] == [
        ("component_weights_total_mass_of_power_chair", "max", 176.3, "kg", "with Captain Seating")]


PROJECT = Path(__file__).resolve().parent.parent
QUICKIE = PROJECT / "data" / "raw" / "Quickie Q6 Edge 3 power wheelchair.pdf"


def test_quickie_regression():
    if not QUICKIE.exists():
        pytest.skip("PDF not present (data/ is not in Git)")
    from product_assistant.evaluate.extraction import evaluate_spec_sheet
    from product_assistant.extract.spec_sheet import read_spec_sheet

    product = read_spec_sheet(QUICKIE).model_dump(mode="json")
    key = json.loads((PROJECT / "answer_keys" / "quickie_q6_edge_3.json").read_text(encoding="utf-8"))
    result = evaluate_spec_sheet(product, key)
    assert result["correct"] == result["total"] == 31
    assert result["extra"] == []
    assert result["warnings_found"] == 1
    assert product["manufacturer"] == "unknown"   # only in the logo

"""Tests for value_parser. Every case here is a real value from the Stage 1 sources.

Run with:  uv run pytest
"""

import pytest

from product_assistant.schema import ValueKind
from product_assistant.values import normalise_size, parse_value


@pytest.mark.parametrize(
    ("raw", "target", "expected_value", "expected_unit"),
    [
        ("80 mm", "mm", 80, "mm"),            # Excel, Hartmann palm width
        (240, "mm", 240, "mm"),               # Excel, a real number
        ("242", "mm", 242, "mm"),             # Excel, a number stored as text
        ('3.5"', "mm", 88.9, "mm"),           # Excel, SW palm width in inches
        ("9.8 cm", "mm", 98, "mm"),           # Excel, SW size M in cm
        ("0,07 mm", "mm", 0.07, "mm"),        # Excel, Swedish decimal comma
        ("300 lbs", "kg", 136.08, "kg"),      # Excel, Quickie user weight
        ("24.4 in", "mm", 619.76, "mm"),      # Excel, Quickie width in inches
        ("2.7 in. (69 mm)", "mm", 69, "mm"),  # PDF, Quickie: metric in brackets wins
        ("5.6mil 0.14mm", "mm", 0.14, "mm"),  # PDF, SW: two units in one cell
        ("9.5\" 242mm", "mm", 242, "mm"),     # PDF, SW length
    ],
)
def test_exact_values(raw, target, expected_value, expected_unit):
    p = parse_value(raw, target)
    assert p.kind == ValueKind.EXACT
    assert p.value == pytest.approx(expected_value, abs=0.01)
    assert p.unit == expected_unit


def test_tolerance():
    p = parse_value("80 ± 5", "mm")  # PDF, Hartmann width
    assert (p.kind, p.value, p.tolerance) == (ValueKind.EXACT, 80, 5)


@pytest.mark.parametrize(
    ("raw", "target", "kind", "value"),
    [
        ("≥ 14", "MPa", ValueKind.MIN, 14),                # PDF, Ansell
        ("≥ 6.0 N", "N", ValueKind.MIN, 6.0),              # PDF, Hartmann
        ("Min.1180", "mm", ValueKind.MIN, 1180),           # PDF, Karma
        ("up to 10 km/h", "km/h", ValueKind.MAX, 10),      # Excel, Quickie
        ("Up to 6.25 mph (10 km/h)", "km/h", ValueKind.MAX, 10),  # PDF, Quickie
        ("< 176,3 kg", "kg", ValueKind.MAX, 176.3),        # Excel, Quickie
        ("Less than 65 dB", "dB", ValueKind.MAX, 65),      # PDF, Quickie
    ],
)
def test_bounds(raw, target, kind, value):
    p = parse_value(raw, target)
    assert p.kind == kind
    assert p.value == pytest.approx(value)


@pytest.mark.parametrize(
    ("raw", "lo", "hi"),
    [
        ("360 - 410", 360, 410),     # PDF, Karma
        ("962-970 mm", 962, 970),    # Excel: no spaces - the dash is not a minus sign!
        ("962 - 970", 962, 970),
        ("205 ~ 285", 205, 285),     # PDF, Karma
        ("(-5) - 15", -5, 15),       # PDF, Karma: a real negative number
    ],
)
def test_ranges(raw, lo, hi):
    p = parse_value(raw, "mm")
    assert p.kind == ValueKind.RANGE
    assert (p.min, p.max) == (lo, hi)


def test_options():
    p = parse_value("395 / 420 / 445 / 470", "mm")  # PDF, Karma Flexx Tall
    assert p.kind == ValueKind.OPTIONS
    assert p.options == [395, 420, 445, 470]
    assert p.warnings  # options from slashes are a guess, so they must be flagged


@pytest.mark.parametrize("raw", [None, "", "-", "n/a", "N/A", " – "])
def test_missing(raw):
    assert parse_value(raw, "mm").kind is None


def test_text():
    p = parse_value("Ambidextrous")
    assert (p.kind, p.text) == (ValueKind.TEXT, "Ambidextrous")


def test_decimal_comma_ambiguity_is_flagged():
    p = parse_value("1,200 mm", "mm")
    assert p.warnings  # 1.2 or 1200? A human should check.


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("Medium", "M"), ("m", "M"), ("XS", "XS"), ("2XL", "2XL"), ("XXL", "XXL"), (None, None)],
)
def test_sizes(raw, expected):
    assert normalise_size(raw) == expected

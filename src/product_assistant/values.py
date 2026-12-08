"""Step 5: parse raw cell or table text into a normalised value.

Handles what we have seen in the Excel and PDF sources:
    "80 mm", 240, "0,07 mm", '3.5"', "9.8 cm", "300 lbs"     -> exact
    "80 ± 5"                                                  -> exact with tolerance
    "≥ 14", "Min. 8", "at least 6 N"                          -> min
    "up to 10 km/h", "< 176,3 kg", "Less than 65 dB", "Max.1230" -> max
    "360 - 410", "205 ~ 285", "962-970 mm", "(-5) - 15"       -> range
    "395 / 420 / 445 / 470"                                   -> options
    "2.7 in. (69 mm)", "5.6mil 0.14mm"                        -> dual units: metric wins
    None, "", "-", "n/a"                                      -> missing
    anything else                                             -> text

Numbers are converted to the requested target unit, e.g. inches -> mm.
"""

import re
from dataclasses import dataclass, field

from product_assistant.schema import Measurement, SourceRef, ValueKind

# ---------------------------------------------------------------------------
# Units: each maps to (dimension, factor to the dimension's base unit)
# ---------------------------------------------------------------------------

UNITS: dict[str, tuple[str, float]] = {
    # length, base mm
    "mm": ("length", 1.0),
    "cm": ("length", 10.0),
    "m": ("length", 1000.0),
    "in": ("length", 25.4),
    "mil": ("length", 0.0254),
    # mass, base kg
    "g": ("mass", 0.001),
    "kg": ("mass", 1.0),
    "lb": ("mass", 0.45359237),
    # distance (a range on one charge), base km; kept apart from length so it stays in km
    "km": ("distance", 1.0),
    "mile": ("distance", 1.609344),
    # speed, base km/h
    "km/h": ("speed", 1.0),
    "mph": ("speed", 1.609344),
    # single-unit dimensions
    "n": ("force", 1.0),
    "mpa": ("pressure", 1.0),
    "%": ("percent", 1.0),
    "°": ("angle", 1.0),
    "db": ("sound", 1.0),
}

# Spellings found in the sources -> canonical unit key above
UNIT_ALIASES: dict[str, str] = {
    '"': "in", "″": "in", "in.": "in", "inch": "in", "inches": "in",
    "mils": "mil",
    "lbs": "lb", "lbs.": "lb", "lb.": "lb",
    "kph": "km/h",
    "miles": "mile", "mi": "mile", "mi.": "mile",
}

# How canonical units are written in the output
UNIT_DISPLAY = {"n": "N", "mpa": "MPa", "db": "dB"}

# A sign only counts when no digit comes right before it: "962-970" is a range, not 962 and -970.
NUMBER = r"\(?(?:(?<!\d)[-+])?\d+(?:[.,]\d+)?\)?"
UNIT = r'(?:km/h|mph|kph|km|miles?|mpa|mm|cm|mils?|inches|inch|in\.?|lbs?\.?|kg|db|m|g|n|%|°|"|″)'
QUANTITY = re.compile(rf"(?P<num>{NUMBER})\s*(?P<unit>{UNIT})?(?![a-z])", re.IGNORECASE)

MISSING = {"", "-", "–", "—", "n/a", "na", "n.a.", "none", "not applicable"}
MIN_PREFIXES = ("≥", ">=", ">", "min.", "min ", "minimum", "at least")
MAX_PREFIXES = ("≤", "<=", "<", "max.", "max ", "maximum", "up to", "less than", "not more than")


@dataclass
class ParsedValue:
    kind: ValueKind | None              # None means missing
    value: float | None = None
    min: float | None = None
    max: float | None = None
    options: list[float] = field(default_factory=list)
    text: str | None = None
    unit: str | None = None
    tolerance: float | None = None
    warnings: list[str] = field(default_factory=list)

    def to_measurement(self, name: str, source: SourceRef) -> Measurement | None:
        if self.kind is None:
            return None
        return Measurement(
            name=name, kind=self.kind, value=self.value, min=self.min, max=self.max,
            options=self.options, text=self.text, unit=self.unit,
            tolerance_plus=self.tolerance, tolerance_minus=self.tolerance, source=source,
        )


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def canonical_unit(raw: str | None) -> str | None:
    if not raw:
        return None
    u = raw.strip().lower()
    u = UNIT_ALIASES.get(u, u)
    return u if u in UNITS else None


def to_number(token: str, warnings: list[str]) -> float:
    token = token.strip().strip("()")
    if "," in token and "." not in token:
        # Decimal comma (Swedish/German style). "1,200" is ambiguous, so flag it.
        if re.fullmatch(r"\d{1,3},\d{3}", token.lstrip("+-")):
            warnings.append(f"'{token}' could be a thousands separator; read as a decimal comma")
        token = token.replace(",", ".")
    return float(token)


def convert(value: float, from_unit: str | None, target_unit: str | None,
            warnings: list[str]) -> tuple[float, str | None]:
    """Convert to target_unit if both units are known and compatible."""
    if from_unit is None:
        return value, target_unit  # no unit in the text: assume the target (e.g. from the header)
    if target_unit is None:
        return value, from_unit
    src_dim, src_factor = UNITS[from_unit]
    tgt_dim, tgt_factor = UNITS[target_unit]
    if src_dim != tgt_dim:
        warnings.append(f"unit '{from_unit}' does not match expected '{target_unit}'; kept as found")
        return value, from_unit
    return round(value * src_factor / tgt_factor, 4), target_unit


def display_unit(unit: str | None) -> str | None:
    return UNIT_DISPLAY.get(unit, unit) if unit else None


# ---------------------------------------------------------------------------
# The parser
# ---------------------------------------------------------------------------

def parse_value(raw: object, target_unit: str | None = None) -> ParsedValue:
    """Parse one raw value. target_unit is the unit the result should be in (e.g. 'mm')."""
    target = canonical_unit(target_unit) if target_unit else None
    warnings: list[str] = []

    # Real numbers from Excel need no text parsing.
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return ParsedValue(ValueKind.EXACT, value=float(raw), unit=display_unit(target))

    text = "" if raw is None else str(raw).strip()
    lowered = text.lower()
    if lowered in MISSING:
        return ParsedValue(None)

    # Qualifier at the start: min / max
    kind = ValueKind.EXACT
    body = text
    for prefixes, k in ((MIN_PREFIXES, ValueKind.MIN), (MAX_PREFIXES, ValueKind.MAX)):
        for p in prefixes:
            if lowered.startswith(p):
                kind, body = k, text[len(p):].strip()
                break
        if kind is not ValueKind.EXACT:
            break

    quantities = list(QUANTITY.finditer(body))
    if not quantities:
        return ParsedValue(ValueKind.TEXT, text=text)

    # A unit written once at the end applies to every number: "962-970 mm", "395 / 420 mm"
    trailing_unit = next((canonical_unit(q["unit"]) for q in reversed(quantities) if q["unit"]), None)

    def number_at(i: int) -> tuple[float, str | None]:
        q = quantities[i]
        unit = canonical_unit(q["unit"]) or trailing_unit
        return convert(to_number(q["num"], warnings), unit, target, warnings)

    # Tolerance: "80 ± 5"
    if "±" in body and len(quantities) >= 2:
        value, unit = number_at(0)
        tol, _ = number_at(1)
        return ParsedValue(kind, value=value, tolerance=tol, unit=display_unit(unit), warnings=warnings)

    # Range: "360 - 410", "205 ~ 285", "(-5) - 15", "10 to 20"
    between = body[quantities[0].end():quantities[1].start()].strip().lower() if len(quantities) >= 2 else ""
    if len(quantities) == 2 and between in {"-", "–", "~", "to"} and kind is ValueKind.EXACT:
        lo, unit = number_at(0)
        hi, _ = number_at(1)
        if lo > hi:
            warnings.append(f"range written high-to-low ({lo} - {hi}); swapped")
            lo, hi = hi, lo
        return ParsedValue(ValueKind.RANGE, min=lo, max=hi, unit=display_unit(unit), warnings=warnings)

    # Options: "395 / 420 / 445 / 470"
    if len(quantities) >= 2 and "/" in body and all(
        body[quantities[i].end():quantities[i + 1].start()].strip() == "/"
        for i in range(len(quantities) - 1)
    ):
        values = [number_at(i)[0] for i in range(len(quantities))]
        unit = number_at(0)[1]
        warnings.append("slash-separated values read as options; the source may mean something else")
        return ParsedValue(ValueKind.OPTIONS, options=values, unit=display_unit(unit), warnings=warnings)

    # Dual units: "2.7 in. (69 mm)", "5.6mil 0.14mm", "300 lbs. (136 kg/21 stone 6 lbs.)"
    if len(quantities) >= 2:
        with_units = [(i, canonical_unit(q["unit"])) for i, q in enumerate(quantities) if q["unit"]]
        exact_match = [i for i, u in with_units if u == target]
        chosen = exact_match[0] if exact_match else 0
        value, unit = number_at(chosen)
        if len(with_units) >= 2:
            warnings.append(f"several quantities in '{text}'; used {value} {display_unit(unit)}")
        else:
            warnings.append(f"several numbers in '{text}'; used the first")
        return ParsedValue(kind, value=value, unit=display_unit(unit), warnings=warnings)

    # One number
    value, unit = number_at(0)
    leftover = QUANTITY.sub("", body).strip(" .,()")
    if leftover:
        warnings.append(f"extra text ignored: '{leftover}'")
    return ParsedValue(kind, value=value, unit=display_unit(unit), warnings=warnings)


# ---------------------------------------------------------------------------
# Sizes
# ---------------------------------------------------------------------------

SIZE_WORDS = {
    "extra small": "XS", "x-small": "XS", "xsmall": "XS",
    "small": "S", "medium": "M", "large": "L",
    "extra large": "XL", "x-large": "XL", "xlarge": "XL",
}


def normalise_size(raw: object) -> str | None:
    """'Medium' -> 'M', 'xl' -> 'XL'. 2XL and XXL are kept as the source writes them."""
    if raw is None:
        return None
    text = str(raw).strip()
    return SIZE_WORDS.get(text.lower(), text.upper())


# ---------------------------------------------------------------------------
# Try it
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    samples = [
        ("80 mm", "mm"), ('3.5"', "mm"), ("9.8 cm", "mm"), ("0,07 mm", "mm"), (240, "mm"),
        ("80 ± 5", "mm"), ("≥ 14", "MPa"), ("up to 10 km/h", "km/h"), ("< 176,3 kg", "kg"),
        ("300 lbs", "kg"), ("962-970 mm", "mm"), ("(-5) - 15", "°"), ("395 / 420 / 445", "mm"),
        ("2.7 in. (69 mm)", "mm"), ("5.6mil 0.14mm", "mm"), ("n/a", "mm"),
        ("Ambidextrous", None), ("Min.1180", "mm"),
    ]
    for raw, unit in samples:
        p = parse_value(raw, unit)
        shown = {k: v for k, v in vars(p).items() if v not in (None, [], "")}
        print(f"{raw!r:>22} -> {shown}")

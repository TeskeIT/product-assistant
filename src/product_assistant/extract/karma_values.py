"""Step 2 for the Karma catalogue: turn the printed cell texts into measurements.

The catalogue uses the same notation for different things and never explains it:
"/" separates caster and rear wheel ("7 / 14"), mm and inches ("340 / 14"), options
("395 / 420 / 445 / 470") or unexplained pairs ("12.1 / 12.5"); codes like "(14Q)",
"Q24" and "F22" are never defined. So the rule is: keep what the text states, invent
nothing it does not.
    - a printed condition stays with its value, as printed: "14Q", "Rear wheel 24",
      "with headrest" (we do not expand Q and F: the document does not say what they mean)
    - "Min.1180 | Max.1230" is a range; "Min. 8" a lower bound; "-" not applicable
    - a bare "/" becomes a list of options, with a note that its meaning is not stated
    - several values with no condition ("435 485") are kept, with a note
    - only the caster column has a "/" whose meaning the header states: it is split
      into caster_size and rear_wheel_size
    - any text the rules do not understand: the cell is skipped and reported
      (empty and flagged beats wrong)
"""

import re
from dataclasses import dataclass, field

from product_assistant.schema import Measurement, SourceRef, ValueKind
from product_assistant.values import parse_value

# Unit of each column, from its printed header
UNITS = {
    "seat_width": "mm", "seat_depth": "mm", "seat_height": "mm", "backrest_height": "mm",
    "armrest": "mm", "footrest": "mm", "backrest_angle": "°", "seat_angle": "°", "leg_angle": "°",
    "max_user_weight": "kg", "heaviest_part": "kg", "total_mass": "kg", "length": "mm",
    "width": "mm", "height": "mm", "folded_length": "mm", "folded_width": "mm", "folded_height": "mm",
}

NUM = r"\(?-?\d+(?:[.,]\d+)?\)?"                              # 435, 9.9, (-5)
VALUE = rf"(?:Min\.\s*|Max\.\s*)?{NUM}(?:\s*[-~]\s*{NUM})?"  # 435, 410 - 460, 360 ~ 455, Min. 8
GROUP = re.compile(
    rf"(?P<values>{VALUE}(?:\s*/\s*{VALUE})*)"                # one value, or "/"-separated values
    rf"(?:\s*\((?P<code>[^)\d]*\d*[A-Za-z][^)]*)\)"           # (14Q), (Q), (with headrest)
    rf"|\s+(?P<rear>Rear wheel\s+\d+[QF]?))?"                  # Rear wheel 24, Rear wheel 14F
)
INCH_ALTERNATIVE = re.compile(r"\(\s*[\d.]+\s*in\s*(?:~\s*[\d.]+\s*in\s*)?\)")


@dataclass
class Parsed:
    measurements: list[Measurement] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)        # worth knowing (info)
    problems: list[str] = field(default_factory=list)     # not understood: cell skipped (warning)


def one_value(text: str, unit: str | None) -> tuple[ValueKind, dict]:
    text = text.strip()
    if text.lower().startswith("min."):
        return ValueKind.MIN, {"value": float(text[4:].strip().replace(",", "."))}
    if text.lower().startswith("max."):
        return ValueKind.MAX, {"value": float(text[4:].strip().replace(",", "."))}
    p = parse_value(text)  # no target unit: the header gives it, and parse_value must not convert
    if p.kind is ValueKind.RANGE:
        return p.kind, {"min": p.min, "max": p.max}
    if p.kind is ValueKind.EXACT:
        return p.kind, {"value": p.value}
    raise ValueError(f"not a single value: {text!r}")


def measurement(name: str, unit: str | None, values: list[str], condition: str | None,
                source: SourceRef) -> Measurement:
    parsed = [one_value(v, unit) for v in values]
    if len(parsed) == 1:
        kind, fields = parsed[0]
        return Measurement(name=name, kind=kind, unit=unit, condition=condition, source=source, **fields)
    if all(kind is ValueKind.EXACT for kind, _ in parsed):
        return Measurement(name=name, kind=ValueKind.OPTIONS, options=[f["value"] for _, f in parsed],
                           unit=unit, condition=condition, source=source)
    raise ValueError(f"a list with ranges or bounds: {values}")


def parse_cell(name: str, text: str, source: SourceRef) -> Parsed:
    out = Parsed()
    unit = UNITS.get(name)
    raw = text.strip()
    if raw in ("", "-"):
        if raw == "-":
            out.notes.append(f"{name}: '-' (not applicable)")
        return out

    # "Min.1180 | Max.1230": two sub-rows that together are one range
    m = re.fullmatch(r"Min\.\s*([\d.]+)\s*\|\s*Max\.\s*([\d.]+)", raw)
    if m:
        lo, hi = float(m[1]), float(m[2])
        out.measurements.append(Measurement(name=name, kind=ValueKind.RANGE, min=lo, max=hi, unit=unit,
                                            source=source))
        return out

    if name in ("seat_width", "seat_depth"):
        # Page 7's header is "(mm/in)": Ergo Live prints "340 / 14" (mm / inch), AGILE only
        # inches ("16"). A seat is never 16 mm, so the size of the number decides.
        m = re.fullmatch(r"(\d{3})\s*/\s*(\d{1,2})", raw)
        if m:
            out.notes.append(f"{name}: '{raw}' read as {m[1]} mm / {m[2]} in")
            out.measurements.append(Measurement(name=name, kind=ValueKind.EXACT, value=float(m[1]),
                                                unit="mm", source=source))
            return out
        m = re.fullmatch(r"\d{1,2}", raw)
        if m and int(raw) <= 40:
            out.notes.append(f"{name}: '{raw}' is in inches (header 'mm/in'); converted to mm")
            out.measurements.append(Measurement(name=name, kind=ValueKind.EXACT, value=round(int(raw) * 25.4, 1),
                                                unit="mm", source=source))
            return out

    text = raw
    if unit != "in" and INCH_ALTERNATIVE.search(text):
        text = INCH_ALTERNATIVE.sub(" ", text)
        out.notes.append(f"{name}: inch conversion in brackets ignored ('{raw}')")

    groups, rest = [], text
    for part in text.split("|"):
        part = part.strip()
        pos = 0
        for g in GROUP.finditer(part):
            if part[pos:g.start()].strip():
                break
            groups.append(g)
            pos = g.end()
        leftover = part[pos:].strip()
        if leftover:
            out.problems.append(f"{name}: could not read '{leftover}' in '{raw}'; value left out")
            return out

    for g in groups:
        values = [v for v in re.split(r"\s*/\s*", g["values"].strip()) if v]
        condition = (g["code"] or g["rear"] or None)
        condition = condition.strip() if condition else None
        if condition and condition.lower() == "with headrest" and len(values) == 2:
            # "955 / 1325 (with headrest)": the condition belongs to the second value
            out.measurements.append(measurement(name, unit, values[:1], None, source))
            out.measurements.append(measurement(name, unit, values[1:], condition, source))
            continue
        try:
            out.measurements.append(measurement(name, unit, values, condition, source))
        except ValueError as e:
            out.problems.append(f"{name}: {e} in '{raw}'; value left out")
            out.measurements.clear()
            return out
        if len(values) > 1 and condition is None:
            out.notes.append(f"{name}: '/' in '{g['values'].strip()}' read as options; "
                             f"the catalogue does not say what it separates")
    if len(groups) > 1 and not any(g["code"] or g["rear"] for g in groups):
        out.notes.append(f"{name}: {len(groups)} values without a stated condition in '{raw}'")
    return out


# --- Front caster / rear wheel -------------------------------------------------------

WHEEL_X = re.compile(r"(?P<caster>\d+(?:\s*/\s*\d+)*)\s*x\s*(?P<pre>[QF])?(?P<wheel>\d+)(?P<post>[QF])?")
WHEEL_LABELLED = re.compile(r"Caster:\s*(?P<caster>\d+(?:\s*/\s*\d+)*)\s*Rear wheel:\s*(?P<wheel>\d+(?:\s*/\s*\d+)*)")
WHEEL_PAIR = re.compile(r"(?P<caster>\d+)\s*/\s*(?P<wheel>\d+)")


def numbers(text: str) -> list[float]:
    return [float(n) for n in re.findall(r"\d+", text)]


def wheel_measurement(name: str, values: list[float], code: str | None, source: SourceRef) -> Measurement:
    values = list(dict.fromkeys(values))  # keep order, drop repeats
    if len(values) == 1:
        return Measurement(name=name, kind=ValueKind.EXACT, value=values[0], unit="in", condition=code, source=source)
    return Measurement(name=name, kind=ValueKind.OPTIONS, options=values, unit="in", condition=code, source=source)


def parse_wheels(text: str, source: SourceRef) -> Parsed:
    """'7 / 14', '7/8 x 24', '8 x Q24', '5 x 24Q', 'Caster: 7/ 8 Rear wheel: 14 / 24',
    '6 / 14 7 / 14' (two configurations), '7 x 16 | 7 x 22' (sub-rows), '24"'."""
    out = Parsed()
    raw = text.strip()
    casters, wheels, codes = [], [], []
    for part in [p.strip() for p in raw.split("|")]:
        if m := WHEEL_LABELLED.fullmatch(part):
            casters += numbers(m["caster"]); wheels += numbers(m["wheel"])
        elif m := WHEEL_X.fullmatch(part):
            casters += numbers(m["caster"]); wheels.append(float(m["wheel"]))
            if m["pre"] or m["post"]:
                codes.append(m["pre"] or m["post"])
        elif re.fullmatch(r"(?:\d+\s*/\s*\d+\s*)+", part):
            for m in WHEEL_PAIR.finditer(part):
                casters.append(float(m["caster"])); wheels.append(float(m["wheel"]))
        elif m := re.fullmatch(r'(\d+)"', part):
            wheels.append(float(m[1]))
            out.notes.append(f"caster_wheel: only one size ('{part}'); read as the rear wheel (casters are not that large)")
        else:
            out.problems.append(f"caster_wheel: could not read '{part}' in '{raw}'; value left out")
            return out
    if len(set(codes)) > 1:
        out.problems.append(f"caster_wheel: different wheel codes {codes} in '{raw}'; value left out")
        return out
    code = codes[0] if codes else None
    if casters:
        out.measurements.append(wheel_measurement("caster_size", casters, None, source))
    if wheels:
        out.measurements.append(wheel_measurement("rear_wheel_size", wheels, code, source))
    if len(set(casters)) > 1 and len(set(wheels)) > 1:
        out.notes.append(f"caster_wheel: '{raw}' lists combinations; kept as separate options, "
                         f"so which caster goes with which wheel is not recorded")
    return out

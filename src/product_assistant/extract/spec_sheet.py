"""Read a product specification sheet: one table of label | value rows, with footnotes.

    uv run extract-spec-sheet "data/raw/Quickie Q6 Edge 3 power wheelchair.pdf"

What such sheets do, and what we do about it (first seen on the Quickie Q6 Edge 3):
    - footnote numbers glued to labels ("Maximum Speed1", "Overall Size2, 6"): split off;
      the footnote text is kept with every value of that row
    - footnotes that state a tolerance ("a variance of +10%, -5%", "(+ or -) 3%"): applied
      to the values as tolerance_plus / tolerance_minus in percent
    - a footnote number with no footnote: a warning (the Quickie sheet refers to 7, prints 1-6)
    - dual units ("6.25 mph (10 km/h)"): the metric value is kept (value_parser)
    - several values in one cell, one per line, with a condition after the value
      ("... with iLevel®", "only United Kingdom"): one measurement per line, condition kept
    - labelled lines ("Length: ...", "Width: ...") and a following unlabelled line belong
      to the same sub-item ("28.9 in. (735 mm) with armrests" is a width)
    - no unit ("B (Group 3)", "Mid-wheel 6® drive", "8-amp"): a text attribute, because a
      number without a unit in a line of words is part of a name or a code
    - "conforms to ... standards" in a note: the standards are listed
Manufacturer and product name are taken from the text only; on the Quickie sheet both are
only in the logo, so they stay "unknown" and the file name, with a warning each.
"""

import json
import re
import sys
from pathlib import Path

import pymupdf

from product_assistant.schema import Issue, Measurement, Product, Severity, SourceRef, ValueKind
from product_assistant.values import parse_value

FOOTNOTE_REF = re.compile(r"^(?P<label>.*?[A-Za-z)])(?P<refs>\d+(?:\s*,\s*\d+)*)$")
FOOTNOTE = re.compile(r"(?m)^(?P<n>\d+)\t?\s*\n(?P<text>(?:(?!^\d+\t?\s*\n).+\n?)+)")
TOLERANCE_PLUS_MINUS = re.compile(r"\+\s*(\d+(?:\.\d+)?)\s*%\s*,\s*-\s*(\d+(?:\.\d+)?)\s*%")
TOLERANCE_SYMMETRIC = re.compile(r"\(\s*\+\s*or\s*-\s*\)\s*(\d+(?:\.\d+)?)\s*%|±\s*(\d+(?:\.\d+)?)\s*%")
SUB_LABEL = re.compile(r"^(?P<sub>[A-Z][A-Za-z ]+?):\s*(?P<rest>.+)$")
# The metric unit to keep, in order of preference, and how to spot it in a line
METRIC = [("km/h", r"km/h"), ("km", r"\bkm\b(?!/)"), ("kg", r"\bkg\b"), ("mm", r"\bmm\b"),
          ("N", r"\d\s*N\b"), ("dB", r"\bdB\b"), ("°", r"°")]
QUANTITY_TEXT = re.compile(r"\([^)]*\d[^)]*\)|\b(?:up to|less than|more than|at least)\b|"
                           r"\d+(?:[.,]\d+)?\s*(?:mph|km/h|lbs?\.?|kg|in\.?|mm|miles?|km|N|dB|°|%)?",
                           re.IGNORECASE)
STANDARD = re.compile(r"ANSI/RESNA|ISO\s?\d+(?:-\d+)?(?:\s+Series)?|AS/NZS\s?[\d.]+\d|EN\s?\d{3,}(?:-\d+)?")


def snake(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def footnotes(page: pymupdf.Page, below: float) -> dict[int, str]:
    text = "".join(b[4] for b in page.get_text("blocks") if b[1] >= below - 1 and re.match(r"\d+\t?\s*\n", b[4]))
    return {int(m["n"]): re.sub(r"\s+", " ", m["text"]).strip() for m in FOOTNOTE.finditer(text)}


def tolerance(note: str) -> tuple[float, float] | None:
    if m := TOLERANCE_PLUS_MINUS.search(note):
        return float(m[1]), float(m[2])
    if m := TOLERANCE_SYMMETRIC.search(note):
        v = float(m[1] or m[2])
        return v, v
    return None


def condition_of(line: str) -> str | None:
    """What is left of a value line once the quantities are removed: 'with iLevel®'."""
    rest = QUANTITY_TEXT.sub(" ", line)
    rest = re.sub(r"\s+", " ", rest).strip(" ,.;")
    return rest or None


def target_unit(line: str) -> str | None:
    return next((unit for unit, pattern in METRIC if re.search(pattern, line)), None)


def parse_row(label: str, value: str, source: SourceRef) -> tuple[list[Measurement], list[str]]:
    """One table row -> measurements (one per value line) and notes."""
    name = snake(label)
    lines = [l.strip() for l in value.splitlines() if l.strip()]
    if not any(re.search(r"\d", l) for l in lines):
        return [Measurement(name=name, kind=ValueKind.TEXT, text=" ".join(lines), source=source)], []
    out, notes, sub = [], [], None
    for line in lines:
        if m := SUB_LABEL.match(line):
            sub, line = snake(m["sub"]), m["rest"]
        elif sub is None and len(lines) > 1:
            pass  # unlabelled lines in a multi-line cell: alternatives of the same value
        field = f"{name}_{sub}" if sub else name
        unit = target_unit(line)
        p = parse_value(line, unit)
        if p.kind is None or p.unit is None:
            # No unit: the number is part of a name or a code ("B (Group 3)", "Mid-wheel 6®
            # drive", "12-volt ... NF-22", "8-amp"), not a measurement. Keep the text.
            out.append(Measurement(name=field, kind=ValueKind.TEXT, text=line, source=source))
            continue
        m = p.to_measurement(field, source)
        m.condition = condition_of(line)
        out.append(m)
        notes += [f"{field}: {w}" for w in p.warnings if not w.startswith("several")]
    return out, notes


def read_spec_sheet(pdf: Path) -> Product:
    doc = pymupdf.open(pdf)
    page = doc[0]
    table = max(page.find_tables().tables, key=lambda t: t.row_count)
    notes_by_number = footnotes(page, table.bbox[3])
    product = Product(manufacturer="unknown", name=pdf.stem, sources=[SourceRef(file=pdf.name)])
    product.issues += [
        Issue(severity=Severity.WARNING, message="Manufacturer is not in the document text; "
              "it may be in a logo (needs the page image)"),
        Issue(severity=Severity.WARNING, message="Product name is not in the document text "
              "(only in the logo); the file name is used"),
    ]
    for i, row in enumerate(table.extract(), start=1):
        if len(row) < 2 or not row[0] or row[1] is None:
            continue
        raw_label = re.sub(r"\s+", " ", row[0]).strip()
        m = FOOTNOTE_REF.match(raw_label)
        label, refs = (m["label"], [int(r) for r in m["refs"].split(",")]) if m else (raw_label, [])
        source = SourceRef(file=pdf.name, page=1, table=1, row=i, raw_text=f"{raw_label} | {row[1]}")
        measurements, notes = parse_row(label, row[1], source)
        for n in refs:
            note = notes_by_number.get(n)
            if note is None:
                product.issues.append(Issue(severity=Severity.WARNING, source=source,
                                            message=f"'{label}' refers to footnote {n}, which is not printed"))
                continue
            tol = tolerance(note)
            for meas in measurements:
                meas.footnotes.append(f"{n}: {note}")
                if tol and meas.kind is not ValueKind.TEXT:
                    meas.tolerance_plus, meas.tolerance_minus = tol
                    meas.tolerance_is_percent = True
        product.attributes += measurements
        product.issues += [Issue(severity=Severity.INFO, message=n, source=source) for n in notes]

    page_text = " ".join(p.get_text() for p in doc)
    conforms = re.search(r"conforms to (?:all applicable )?(.+?) standards", page_text, re.S)
    if conforms:
        for code in STANDARD.findall(re.sub(r"\s+", " ", conforms[1])):
            product.attributes.append(Measurement(name="standard", kind=ValueKind.TEXT, text=code,
                                                  source=SourceRef(file=pdf.name, page=1, raw_text=conforms[0][:200])))
    if re.search(r"\bPower Chair\b", page_text, re.I):
        product.category = "power wheelchair"
    return product


def main(pdf: Path) -> Path:
    product = read_spec_sheet(pdf)
    out = Path("data/extracted") / f"{pdf.stem}.products.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([product.model_dump(mode="json", exclude_defaults=True)], indent=2,
                              ensure_ascii=False), encoding="utf-8")
    for m in product.attributes:
        value = {"exact": lambda: m.value, "min": lambda: f">= {m.value}", "max": lambda: f"<= {m.value}",
                 "range": lambda: f"{m.min}-{m.max}", "options": lambda: m.options,
                 "text": lambda: m.text}[m.kind.value]()
        extra = (f"  [{m.condition}]" if m.condition else "") + \
                (f"  +{m.tolerance_plus:g}/-{m.tolerance_minus:g} %" if m.tolerance_is_percent else "")
        print(f"  {m.name:42} {str(value):28} {m.unit or '':5}{extra}")
    for i in product.issues:
        print(f"  {i.severity.value.upper():7} {i.message}")
    print(f"Wrote {out}")
    return out


def cli() -> None:
    """The command line (see the module docstring)."""
    main(Path(sys.argv[1]))


if __name__ == "__main__":
    cli()

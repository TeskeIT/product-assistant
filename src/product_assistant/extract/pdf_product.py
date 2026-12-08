"""PDF steps 3-6: turn classified tables into one Product record.

    3. Normalise shape: tables with one variant per column are turned so every
       variant becomes a record, the same as tables with one variant per row.
    4. Split combined cells: "XS\\n(5 – 6)" -> size "XS" + hand size 5-6.
    5. Parse values with value_parser: "95 ± 5", "≥ 6.0 N", "150 pieces".
    6. Join the tables by size and build the Product, with page/table/row on every value.

What this does NOT do: facts written in prose (latex-free, colour, device class).
Those need an LLM (Stage 7) and will show up as missing in the evaluation.

Usage:
    uv run extract-pdf "data/raw/Hartmann Peha-soft nitrile fino.pdf"
Writes:
    data/extracted/<file>.products.json
"""

import json
import re
import sys
from pathlib import Path

from product_assistant.extract.pdf_tables import ClassifiedTable, read_tables
from product_assistant.schema import Issue, Measurement, Product, Severity, SourceRef, ValueKind, Variant
from product_assistant.values import normalise_size, parse_value

# Label (lower-case, first match wins) -> what it means.
#   ("item",)                  item number
#   ("size",)                  size cell, possibly with a hand-size range
#   ("measure", name, unit)    a per-variant measurement
LABELS: list[tuple[str, tuple]] = [
    (r"reference|item no|product code|article|ref\.? ?no", ("item",)),
    (r"^size", ("size",)),
    (r"dispenser|per box|gloves per box", ("measure", "per_box", None)),
    (r"transport carton|per case|boxes per case", ("measure", "boxes_per_case", None)),
    (r"length", ("measure", "length", "mm")),
    (r"palm width|width", ("measure", "palm_width", "mm")),
]

# "XS (5 – 6)", "S 6½ – 7", "XL (9.5 - 10)", "M\n(7 – 8)"
SIZE_CELL = re.compile(r"^\s*(?P<size>[0-9]?X{0,3}[SML]|X{1,3}L)\b\s*\(?(?P<hand>[^)]*)\)?\s*$",
                       re.IGNORECASE)


def meaning(label: str) -> tuple | None:
    text = label.lower().replace("\n", " ")
    for pattern, role in LABELS:
        if re.search(pattern, text):
            return role
    return None


def as_records(table: ClassifiedTable) -> list[dict[str, tuple[str, SourceRef]]]:
    """One dict per variant: {label: (cell text, source)}. Works for both orientations."""
    rows = table.rows
    records = []
    if table.orientation == "rows":
        header = rows[0]
        for r, row in enumerate(rows[1:], start=2):
            records.append({
                header[c]: (row[c], SourceRef(page=table.page, table=table.index, row=r,
                                              raw_text=row[c], file=""))
                for c in range(min(len(header), len(row))) if header[c]
            })
    else:  # columns: first column holds the labels, each other column is a variant
        labels = [row[0] for row in rows]
        for c in range(1, max(len(r) for r in rows)):
            records.append({
                labels[r]: (rows[r][c] if c < len(rows[r]) else "",
                            SourceRef(page=table.page, table=table.index, row=r + 1,
                                      raw_text=rows[r][c] if c < len(rows[r]) else "", file=""))
                for r in range(len(rows)) if labels[r]
            })
    return records


def split_size(cell: str) -> tuple[str | None, str | None]:
    """'XS\\n(5 – 6)' -> ('XS', '5 – 6').  'S 6½ – 7' -> ('S', '6.5 – 7')."""
    text = cell.replace("\n", " ").replace("½", ".5").strip()
    m = SIZE_CELL.match(text)
    if not m:
        return None, None
    hand = m["hand"].strip() or None
    return normalise_size(m["size"]), hand


def build_product(pdf_path: Path) -> Product:
    file = pdf_path.name
    tables = read_tables(pdf_path)

    def src(s: SourceRef) -> SourceRef:
        return s.model_copy(update={"file": file})

    # --- Metadata from the page header (first one only; the rest are repeats)
    headers = [t for t in tables if t.kind == "page_header"]
    name, spec_number, spec_date = pdf_path.stem, None, None
    if headers:
        cells = [c for row in headers[0].rows for c in row if c]
        name = cells[0].split("\n")[0].strip()
        for i, c in enumerate(cells):
            if c.lower().startswith("spec.-no") and i + 1 < len(cells):
                spec_number = cells[i + 1]
            if c.lower().startswith("date") and i + 1 < len(cells):
                spec_date = cells[i + 1]

    product = Product(manufacturer="unknown", name=name, sources=[SourceRef(file=file)])
    head_src = SourceRef(file=file, page=headers[0].page, table=headers[0].index) if headers else None
    for attr, value in (("spec_number", spec_number), ("spec_date", spec_date)):
        if value:
            product.attributes.append(Measurement(name=attr, kind=ValueKind.TEXT, text=value,
                                                  source=head_src))
    if len(headers) > 1:
        product.issues.append(Issue(
            severity=Severity.INFO,
            message=f"Page header detected as a table on {len(headers)} pages; used once as metadata"))
    product.issues.append(Issue(
        severity=Severity.WARNING,
        message="Manufacturer is not in any table; needs prose extraction (Stage 7)"))

    # --- Variants: join every size-based table by size
    variants: dict[str, Variant] = {}
    for table in (t for t in tables if t.kind in ("variants", "dimensions")):
        for record in as_records(table):
            size, hand, item = None, None, None
            measures: list[tuple[str, str | None, str, SourceRef]] = []
            for label, (cell, s) in record.items():
                role = meaning(label)
                if role is None or not cell:
                    continue
                if role[0] == "size":
                    size, hand = split_size(cell)
                    size_src = src(s)
                elif role[0] == "item":
                    item = cell
                elif role[0] == "measure":
                    unit = role[2] or ("mm" if "mm" in label.lower() else None)
                    measures.append((role[1], unit, cell, src(s)))
            if size is None:
                continue
            variant = variants.setdefault(size, Variant(key=size, options={"size": size}))
            if item:
                variant.item_number = item
                variant.key = item
            if hand and not any(m.name == "hand_size" for m in variant.measurements):
                parsed = parse_value(hand)
                m = parsed.to_measurement("hand_size", size_src)
                if m:
                    variant.measurements.append(m)
            for name_, unit, cell, s in measures:
                parsed = parse_value(cell, unit)
                m = parsed.to_measurement(name_, s)
                if m is None:
                    continue
                variant.measurements.append(m)
                for w in parsed.warnings:
                    if "extra text ignored" not in w:  # "150 pieces" is expected
                        product.issues.append(Issue(severity=Severity.INFO,
                                                    message=f"{size} {name_}: {w}", source=s))
    product.variants = list(variants.values())
    missing_items = [v.options["size"] for v in product.variants if not v.item_number]
    if missing_items:
        product.issues.append(Issue(severity=Severity.WARNING,
                                    message=f"No item number found for sizes {missing_items}"))

    # --- Thickness: one value per glove zone, the same for all sizes -> product attributes
    for table in (t for t in tables if t.kind == "thickness"):
        zones = [z.lower() for z in table.rows[0][1:]]
        for r, row in enumerate(table.rows[1:], start=2):
            for zone, cell in zip(zones, row[1:]):
                parsed = parse_value(cell, "mm")
                name_ = f"{zone.replace(' ', '_')}_thickness"
                m = parsed.to_measurement(name_, SourceRef(file=file, page=table.page,
                                                           table=table.index, row=r, raw_text=cell))
                if m:
                    # Film thickness is published as an average, never as a guaranteed minimum.
                    m.typical = True
                    product.attributes.append(m)

    # --- Requirements: requirement column -> min, measured column -> typical value
    for table in (t for t in tables if t.kind == "requirements"):
        header_row = next((r for r in table.rows if any("requirement" in c.lower() for c in r)), None)
        if header_row is None:
            continue
        req_col = next(i for i, c in enumerate(header_row) if "requirement" in c.lower())
        meas_col = next((i for i, c in enumerate(header_row)
                         if "average" in c.lower() or "typical" in c.lower()), None)
        quantity = table.rows[0][0].split("/")[0].strip().lower().replace(" ", "_") or "requirement"
        for r, row in enumerate(table.rows, start=1):
            if row is header_row or r == 1 or req_col >= len(row):
                continue
            s = SourceRef(file=file, page=table.page, table=table.index, row=r)
            req = parse_value(row[req_col], "N").to_measurement(
                quantity, s.model_copy(update={"raw_text": row[req_col]}))
            if req:
                product.attributes.append(req)
            if meas_col is not None and meas_col < len(row):
                meas = parse_value(row[meas_col], "N").to_measurement(
                    f"{quantity}_measured", s.model_copy(update={"raw_text": row[meas_col]}))
                if meas:
                    meas.typical = True
                    product.attributes.append(meas)

    # --- Standards: first cell of each row, without the trailing colon
    for table in (t for t in tables if t.kind == "standards"):
        for r, row in enumerate(table.rows, start=1):
            code = row[0].rstrip(":").strip()
            product.attributes.append(Measurement(
                name="standard", kind=ValueKind.TEXT, text=code,
                source=SourceRef(file=file, page=table.page, table=table.index, row=r, raw_text=row[0])))

    # --- Tables we deliberately ignored, so a human can double-check
    for t in tables:
        if t.kind in ("not_data", "unknown"):
            product.issues.append(Issue(
                severity=Severity.INFO if t.kind == "not_data" else Severity.WARNING,
                message=f"Page {t.page} table {t.index} ignored ({t.kind}: {t.reason})",
                source=SourceRef(file=file, page=t.page, table=t.index)))
    return product


def main(pdf_path: Path) -> Path:
    product = build_product(pdf_path)
    out_dir = Path("data/extracted")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{pdf_path.stem}.products.json"
    out_path.write_text(
        json.dumps([product.model_dump(mode="json", exclude_defaults=True)], indent=2,
                   ensure_ascii=False), encoding="utf-8")

    print(f"{product.name}: {len(product.variants)} variants, {len(product.attributes)} attributes")
    for v in product.variants:
        ms = ", ".join(
            f"{m.name}={m.value if m.value is not None else f'{m.min}-{m.max}'}"
            + (f"±{m.tolerance_plus:g}" if m.tolerance_plus else "") for m in v.measurements)
        print(f"  {v.key:10} {v.options}  {ms}")
    print("Attributes: " + ", ".join(
        f"{a.name}={a.text or a.value}" for a in product.attributes))
    print("Issues:")
    for i in product.issues:
        print(f"  {i.severity.value.upper():7} {i.message}")
    print(f"Wrote {out_path}")
    return out_path


def cli() -> None:
    """The command line (see the module docstring)."""
    main(Path(sys.argv[1]))


if __name__ == "__main__":
    cli()

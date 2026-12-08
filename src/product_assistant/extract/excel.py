"""Step 6: build Product -> Variant records from an Excel sheet.

Works on both layouts:
    row-oriented sheets  (one row per variant)      -> excel_rows.read_rows
    transposed sheets    (one column per product)   -> excel_rows.read_transposed
Both produce the same row dicts, so everything below is shared. Only the
column mapping differs per sheet.

Usage:
    uv run extract-excel data/synthetic/messy_catalogue.xlsx Gloves
    uv run extract-excel data/synthetic/messy_catalogue.xlsx Wheelchairs
Writes:
    data/extracted/<file>.<sheet>.products.json
"""

import json
import re
import sys
from pathlib import Path

from product_assistant.extract.excel_rows import CellValue, read_rows, read_transposed
from product_assistant.schema import Issue, Measurement, Product, Severity, SourceRef, ValueKind, Variant
from product_assistant.values import normalise_size, parse_value

# ---------------------------------------------------------------------------
# Column mappings. Keys are lower-case column (or attribute) names.
#   ("product", field)              a Product field: manufacturer or name
#   ("item",)                       the variant's item number
#   ("option", name)                part of what makes a variant unique
#   ("shared", name)                text attribute shared by all variants
#   ("measure", name, unit, unit_in_header)
#                                   per-variant measurement; unit_in_header=True
#                                   means a bare number may safely take `unit`
#   ("pair", name_a, name_b, unit)  two values in one cell: "6 / 14", '6" x 14"'
#   ("ignore",)                     not product data
# ---------------------------------------------------------------------------

GLOVES_MAP: dict[str, tuple] = {
    "manufacturer": ("product", "manufacturer"),
    "product": ("product", "name"),
    "item no.": ("item",),
    "size": ("option", "size"),
    "colour": ("shared", "colour"),
    "dimensions / length (mm)": ("measure", "length", "mm", True),
    "dimensions / palm width": ("measure", "palm_width", "mm", False),
    "dimensions / thickness palm": ("measure", "palm_thickness", "mm", False),
    "packaging / per box": ("measure", "per_box", None, True),
    "packaging / boxes / case": ("measure", "boxes_per_case", None, True),
    "valid from": ("ignore",),
}

WHEELCHAIRS_MAP: dict[str, tuple] = {
    "model": ("product", "name"),
    "manufacturer": ("product", "manufacturer"),
    "max. user weight": ("measure", "max_user_weight", "kg", False),
    "total mass": ("measure", "total_mass", "kg", False),
    "overall width": ("measure", "overall_width", "mm", False),
    "overall length": ("measure", "overall_length", "mm", False),
    "seat width": ("measure", "seat_width", "mm", False),
    "turning radius": ("measure", "turning_radius", "mm", False),
    "max speed": ("measure", "max_speed", "km/h", False),
    # Wheel sizes are quoted in inches by convention, even when no unit is written.
    "wheels (caster / rear)": ("pair", "caster_wheel_size", "rear_wheel_size", "in"),
}

SHEETS = {
    "Gloves": ("rows", GLOVES_MAP),
    "Wheelchairs": ("transposed", WHEELCHAIRS_MAP),
}

PAIR_SPLIT = re.compile(r"\s*(?:/|x|×)\s*", re.IGNORECASE)


def source_for(cell: CellValue, file: str, sheet: str) -> SourceRef:
    raw = None if cell.value is None else str(cell.value)
    return SourceRef(file=file, sheet=sheet, cell=cell.coordinate, raw_text=raw)


def has_unit(raw: object) -> bool:
    """True if a text value carries its own unit (anything after the number)."""
    if raw is None or isinstance(raw, (int, float)):
        return False
    return bool(re.search(r"[a-z\"″%°]", str(raw), re.IGNORECASE))


def build_products(
    rows: list[dict[str, CellValue]], file: str, sheet: str, column_map: dict[str, tuple]
) -> list[Product]:
    products: dict[tuple[str, str], Product] = {}
    seen_rows: dict[tuple[str, str, str], dict[str, object]] = {}
    unmapped: set[str] = set()

    for row in rows:
        roles: dict[str, tuple[tuple, CellValue]] = {}
        for column, cell in row.items():
            mapping = column_map.get(column.lower())
            if mapping is None:
                unmapped.add(column)
            else:
                roles[column] = (mapping, cell)

        def first(role: str, field: str | None = None) -> CellValue | None:
            for mapping, cell in roles.values():
                if mapping[0] == role and (field is None or mapping[1] == field):
                    return cell
            return None

        manufacturer = first("product", "manufacturer")
        name = first("product", "name")
        prod_key = (
            str(manufacturer.value).strip() if manufacturer and manufacturer.value else "unknown",
            str(name.value).strip(),
        )
        product = products.get(prod_key)
        if product is None:
            product = Product(manufacturer=prod_key[0], name=prod_key[1],
                              sources=[SourceRef(file=file, sheet=sheet)])
            products[prod_key] = product
            if prod_key[0] == "unknown":
                product.issues.append(Issue(severity=Severity.WARNING,
                                            message="No manufacturer found"))

        item = first("item")
        item_number = str(item.value).strip() if item and item.value is not None else None
        variant = Variant(key="", item_number=item_number)

        for column, (mapping, cell) in roles.items():
            role = mapping[0]
            src = source_for(cell, file, sheet)

            if role == "option":
                size = normalise_size(cell.value)
                if size is not None:
                    variant.options[mapping[1]] = size
                    if str(cell.value).strip() != size:
                        product.issues.append(Issue(
                            severity=Severity.INFO,
                            message=f"Size '{cell.value}' normalised to '{size}'", source=src))

            elif role == "shared":
                text = str(cell.value).strip().lower() if cell.value is not None else None
                if text is None:
                    continue
                existing = next((a for a in product.attributes if a.name == mapping[1]), None)
                if existing is None:
                    product.attributes.append(Measurement(
                        name=mapping[1], kind=ValueKind.TEXT, text=text, source=src))
                elif existing.text != text:
                    product.issues.append(Issue(
                        severity=Severity.ERROR,
                        message=f"{mapping[1]} differs between variants: "
                                f"'{existing.text}' vs '{text}'", source=src))

            elif role == "measure":
                _, measure_name, unit, unit_in_header = mapping
                parsed = parse_value(cell.value, unit)
                measurement = parsed.to_measurement(measure_name, src)
                if measurement is None:
                    continue
                variant.measurements.append(measurement)
                for w in parsed.warnings:
                    product.issues.append(Issue(
                        severity=Severity.INFO, message=f"{measure_name}: {w}", source=src))
                if unit and not unit_in_header and not has_unit(cell.value) \
                        and measurement.kind is not ValueKind.TEXT:
                    product.issues.append(Issue(
                        severity=Severity.INFO,
                        message=f"{measure_name}: no unit in '{cell.value}'; assumed {unit}",
                        source=src))

            elif role == "pair":
                _, name_a, name_b, unit = mapping
                if cell.value is None:
                    continue
                parts = PAIR_SPLIT.split(str(cell.value).strip())
                if len(parts) != 2:
                    product.issues.append(Issue(
                        severity=Severity.WARNING,
                        message=f"Expected two values in '{cell.value}'", source=src))
                    continue
                for part, part_name in zip(parts, (name_a, name_b)):
                    parsed = parse_value(part, unit)
                    m = parsed.to_measurement(part_name, src)
                    if m is not None:
                        m.unit = unit  # keep wheel sizes in inches: that is how they are sold
                        variant.measurements.append(m)

        # Variant key: the item number, or a key built from the options
        if item_number:
            variant.key = item_number
        else:
            options = ", ".join(f"{k}={v}" for k, v in sorted(variant.options.items()))
            variant.key = f"{prod_key[1]}" + (f" [{options}]" if options else "")

        # Duplicates: the same key twice
        full_key = (*prod_key, variant.key)
        raw_values = {col: cell.value for col, cell in row.items()}
        if full_key in seen_rows:
            identical = seen_rows[full_key] == raw_values
            anchor = item or name
            product.issues.append(Issue(
                severity=Severity.WARNING if identical else Severity.ERROR,
                message=(f"Variant {variant.key} appears more than once"
                         + (" (identical rows; kept the first)" if identical
                            else " with different values; kept the first, please check")),
                source=source_for(anchor, file, sheet),
            ))
            continue
        seen_rows[full_key] = raw_values
        product.variants.append(variant)

    if unmapped and products:
        next(iter(products.values())).issues.append(Issue(
            severity=Severity.WARNING, message=f"Unmapped columns ignored: {sorted(unmapped)}"))

    return list(products.values())


def main(path: Path, sheet: str) -> Path:
    layout, column_map = SHEETS[sheet]
    if layout == "rows":
        rows, skipped, _ = read_rows(path, sheet)
        notes = [f"{len(skipped)} non-data rows skipped"]
    else:
        rows, notes = read_transposed(path, sheet)

    products = build_products(rows, path.name, sheet, column_map)

    out_dir = Path("data/extracted")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{path.stem}.{sheet}.products.json"
    out_path.write_text(
        json.dumps([p.model_dump(mode="json", exclude_defaults=True) for p in products],
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Sheet '{sheet}' ({layout}): {len(products)} products, "
          f"{sum(len(p.variants) for p in products)} variants from {len(rows)} rows"
          + (f"; {'; '.join(notes)}" if notes else ""))
    for p in products:
        print(f"\n{p.manufacturer} / {p.name}: {len(p.variants)} variants")
        for issue in p.issues:
            where = f" [{issue.source.cell}]" if issue.source and issue.source.cell else ""
            print(f"  {issue.severity.value.upper():7}{where} {issue.message}")
    print(f"\nWrote {out_path}")
    return out_path


def cli() -> None:
    """The command line (see the module docstring)."""
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "Gloves")


if __name__ == "__main__":
    cli()

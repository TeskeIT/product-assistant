"""Step 6: build Product -> Variant records from a row-oriented Excel sheet.

Combines excel_rows (clean rows with cell coordinates) and value_parser
(normalised values), and records anything doubtful as an Issue.

Usage:
    uv run extract_excel.py data/synthetic/messy_catalogue.xlsx Gloves
Writes:
    data/extracted/<file>.<sheet>.products.json
"""

import json
import sys
from pathlib import Path

from excel_rows import CellValue, SkippedRow, read_rows
from product_schema import Issue, Measurement, Product, Severity, SourceRef, ValueKind, Variant
from value_parser import normalise_size, parse_value

# ---------------------------------------------------------------------------
# What each column means. Keys are lower-case header names from excel_rows.
#   role "product"   -> a Product field
#   role "item"      -> the variant's item number
#   role "option"    -> part of what makes a variant unique (size, seat width ...)
#   role "shared"    -> an attribute that should be the same for all variants
#   role "measure"   -> a per-variant measurement: (name, target unit)
#   role "ignore"    -> not product data
# ---------------------------------------------------------------------------

COLUMN_MAP: dict[str, tuple] = {
    "manufacturer": ("product", "manufacturer"),
    "product": ("product", "name"),
    "item no.": ("item",),
    "size": ("option", "size"),
    "colour": ("shared", "colour"),
    "dimensions / length (mm)": ("measure", "length", "mm"),
    "dimensions / palm width": ("measure", "palm_width", "mm"),
    "dimensions / thickness palm": ("measure", "palm_thickness", "mm"),
    "packaging / per box": ("measure", "per_box", None),
    "packaging / boxes / case": ("measure", "boxes_per_case", None),
    "valid from": ("ignore",),
}


def source_for(cell: CellValue, file: str, sheet: str) -> SourceRef:
    raw = None if cell.value is None else str(cell.value)
    return SourceRef(file=file, sheet=sheet, cell=cell.coordinate, raw_text=raw)


def build_products(
    rows: list[dict[str, CellValue]], skipped: list[SkippedRow], file: str, sheet: str
) -> list[Product]:
    products: dict[tuple[str, str], Product] = {}
    # raw values per variant, to compare duplicates: key -> {column: value}
    seen_rows: dict[tuple[str, str, str], dict[str, object]] = {}
    unmapped: set[str] = set()

    for row in rows:
        roles = {}
        for column, cell in row.items():
            mapping = COLUMN_MAP.get(column.lower())
            if mapping is None:
                unmapped.add(column)
                continue
            roles[column] = (mapping, cell)

        def first(role: str, field: str | None = None) -> CellValue | None:
            for mapping, cell in roles.values():
                if mapping[0] == role and (field is None or mapping[1] == field):
                    return cell
            return None

        manufacturer = first("product", "manufacturer")
        name = first("product", "name")
        item = first("item")
        prod_key = (str(manufacturer.value).strip(), str(name.value).strip())

        product = products.get(prod_key)
        if product is None:
            product = Product(
                manufacturer=prod_key[0],
                name=prod_key[1],
                sources=[SourceRef(file=file, sheet=sheet)],
            )
            products[prod_key] = product

        item_number = str(item.value).strip()
        variant_key = (*prod_key, item_number)
        raw_values = {col: cell.value for col, cell in row.items()}

        # --- Duplicates: same item number twice
        if variant_key in seen_rows:
            identical = seen_rows[variant_key] == raw_values
            product.issues.append(Issue(
                severity=Severity.WARNING if identical else Severity.ERROR,
                message=(f"Item {item_number} appears more than once"
                         + (" (identical rows; kept the first)" if identical
                            else " with different values; kept the first, please check")),
                source=source_for(item, file, sheet),
            ))
            continue
        seen_rows[variant_key] = raw_values

        variant = Variant(key=item_number, item_number=item_number)

        for column, (mapping, cell) in roles.items():
            role = mapping[0]
            src = source_for(cell, file, sheet)

            if role == "option":
                raw_size = cell.value
                size = normalise_size(raw_size)
                if size is not None:
                    variant.options[mapping[1]] = size
                    if str(raw_size).strip() != size:
                        product.issues.append(Issue(
                            severity=Severity.INFO,
                            message=f"Size '{raw_size}' normalised to '{size}'", source=src))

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
                _, measure_name, unit = mapping
                parsed = parse_value(cell.value, unit)
                measurement = parsed.to_measurement(measure_name, src)
                if measurement is not None:
                    variant.measurements.append(measurement)
                for w in parsed.warnings:
                    product.issues.append(Issue(
                        severity=Severity.INFO, message=f"{measure_name}: {w}", source=src))

        product.variants.append(variant)

    # Report anything we could not place, once per sheet
    if unmapped:
        for product in products.values():
            product.issues.append(Issue(
                severity=Severity.WARNING,
                message=f"Unmapped columns ignored: {sorted(unmapped)}"))
            break

    return list(products.values())


def main(path: Path, sheet: str) -> Path:
    rows, skipped, info = read_rows(path, sheet)
    products = build_products(rows, skipped, path.name, sheet)

    out_dir = Path("data/extracted")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{path.stem}.{sheet}.products.json"
    out_path.write_text(
        json.dumps([p.model_dump(mode="json", exclude_defaults=True) for p in products],
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"{len(products)} products, {sum(len(p.variants) for p in products)} variants "
          f"from {len(rows)} rows ({len(skipped)} non-data rows skipped)")
    for p in products:
        print(f"\n{p.manufacturer} / {p.name}: {len(p.variants)} variants")
        for issue in p.issues:
            where = f" [{issue.source.cell}]" if issue.source and issue.source.cell else ""
            print(f"  {issue.severity.value.upper():7}{where} {issue.message}")
    print(f"\nWrote {out_path}")
    return out_path


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "Gloves")

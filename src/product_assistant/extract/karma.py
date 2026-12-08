"""Read the Karma Medical wheelchair catalogue: four tables, each printed across two
facing pages (dimensions on the left, weights and sizes on the right), full of merged
cells and with no item numbers. One output row per variant (one nominal seat width).

    uv run extract-karma

Step 1, the GRID (read_karma): each value is the cell text as printed, so this step can
be checked on its own (answer_keys/karma_grid_sample.json).
Step 2, the VALUES (build_products, rules in extract/karma_values.py): texts like "9.9 (Q) 9.8 (F)"
or "Min.1180 | Max.1230" become measurements with their printed conditions.
"""

import json
import sys
from pathlib import Path

import pymupdf

from product_assistant.extract.karma_values import parse_cell, parse_wheels
from product_assistant.schema import Issue, Measurement, Product, Severity, SourceRef, ValueKind, Variant
from product_assistant.extract.ruled_tables import flag_block, join_halves, read_ruled_table

PAGE_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8)]  # left page (dimensions), right page (weights)
KEY_COLUMN = "Nominal seat width"

# Short names for the columns, by the start of the printed header (headers vary: "(mm)" or "(mm/in)")
COLUMNS = {
    "series": "series", "product": "product name",
    "seat_width": "nominal seat width", "seat_depth": "nominal seat depth",
    "caster_wheel": "front caster", "seat_height": "seat surface height",
    "backrest_height": "backrest height", "armrest": "armrest to seat",
    "footrest": "footrest to seat", "backrest_angle": "backrest angle",
    "seat_angle": "seat plane angle", "leg_angle": "leg to seat",
    "max_user_weight": "maximum user", "heaviest_part": "mass of the heaviest",
    "total_mass": "total mass", "length": "overall length", "width": "overall width",
    "height": "overall height", "folded_length": "folded length",
    "folded_width": "folded width", "folded_height": "folded height",
}


LEFT_PAGE_COLUMNS = {"series", "product", "seat_width", "seat_depth", "caster_wheel", "seat_height",
                     "backrest_height", "armrest", "footrest", "backrest_angle", "seat_angle"}
PRINTED_PAGE_OFFSET = 65  # PDF page 1 is page 66 of the printed catalogue


def column_code(header: str) -> str | None:
    h = header.lower()
    return next((code for code, start in COLUMNS.items() if h.startswith(start)), None)


def read_karma(pdf: Path) -> tuple[list[dict], list[str]]:
    doc = pymupdf.open(pdf)
    out, problems = [], []
    for left, right in PAGE_PAIRS:
        rows, found = join_halves(read_ruled_table(doc, left - 1), read_ruled_table(doc, right - 1), KEY_COLUMN)
        flag_block(rows, "Product Name")
        problems += found
        for row in rows:
            record = {"_pages": [left, right], "_y": round(row.top, 1), "_needs_review": row.repaired,
                      "_notes": row.notes}
            for header, cells in row.values.items():
                code = column_code(header)
                if code is None:
                    problems.append(f"p{left}/{right}: unknown column {header!r}")
                    continue
                record[code] = " | ".join(c.text for c in cells)
            out.append(record)
    return out, problems


def build_products(rows: list[dict], file: str) -> list[Product]:
    """Step 2: one Product per product name, one Variant per row, every value parsed."""
    products: dict[str, Product] = {}
    counts: dict[str, int] = {}
    for r in rows:
        name = r["product"]
        product = products.get(name)
        if product is None:
            product = products[name] = Product(
                manufacturer="unknown", name=name, category="wheelchair",
                attributes=[Measurement(name="series", kind=ValueKind.TEXT, text=r["series"],
                                        source=SourceRef(file=file, page=r["_pages"][0], raw_text=r["series"]))],
                issues=[Issue(severity=Severity.WARNING, message="Manufacturer is not stated anywhere in the "
                              "document (text or metadata); only our file name says 'Karma Medical'")],
                sources=[SourceRef(file=file)])
        counts[name] = counts.get(name, 0) + 1
        n = counts[name]
        variant = Variant(key=f"{name} #{n}", options={"seat_width": r["seat_width"]})
        for code in COLUMNS:
            if code in ("series", "product"):
                continue
            page = r["_pages"][0] if code in LEFT_PAGE_COLUMNS else r["_pages"][1]
            source = SourceRef(file=file, page=page, printed_page=str(page + PRINTED_PAGE_OFFSET),
                               row=n, raw_text=r[code])
            parsed = parse_wheels(r[code], source) if code == "caster_wheel" else parse_cell(code, r[code], source)
            variant.measurements += parsed.measurements
            product.issues += [Issue(severity=Severity.INFO, message=f"{variant.key}: {note}", source=source)
                               for note in parsed.notes if "not applicable" not in note]
            product.issues += [Issue(severity=Severity.WARNING, message=f"{variant.key}: {p}", source=source)
                               for p in parsed.problems]
        for note in r["_notes"]:
            product.issues.append(Issue(severity=Severity.INFO, message=f"{variant.key}: {note}"))
        if r["_needs_review"]:
            product.issues.append(Issue(severity=Severity.WARNING, message=f"{variant.key}: the table grid around "
                                        f"this row is damaged in the PDF; check its values by eye",
                                        source=SourceRef(file=file, page=r["_pages"][0], row=n)))
        product.variants.append(variant)
    return list(products.values())


def main(pdf: Path) -> Path:
    rows, problems = read_karma(pdf)
    out_dir = Path("data/extracted")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{pdf.stem}.rows.json").write_text(
        json.dumps({"rows": rows, "problems": problems}, indent=2, ensure_ascii=False), encoding="utf-8")
    products = build_products(rows, pdf.name)
    out = out_dir / f"{pdf.stem}.products.json"
    out.write_text(json.dumps([p.model_dump(mode="json", exclude_defaults=True) for p in products],
                              indent=2, ensure_ascii=False), encoding="utf-8")
    issues = [i for p in products for i in p.issues]
    print(f"Grid: {len(rows)} variants; {sum(r['_needs_review'] for r in rows)} flagged for review; "
          f"{sum(bool(r['_notes']) for r in rows)} with a repaired cut cell; {len(problems)} problem(s)")
    for p in problems:
        print("  ", p)
    print(f"Values: {len(products)} products, "
          f"{sum(len(v.measurements) for p in products for v in p.variants)} measurements, "
          f"{sum(1 for i in issues if i.severity == Severity.WARNING)} warnings, "
          f"{sum(1 for i in issues if i.severity == Severity.INFO)} notes")
    for i in issues:
        if i.severity == Severity.WARNING and "Manufacturer" not in i.message:
            print("   WARNING", i.message)
    print(f"Wrote {out_dir / (pdf.stem + '.rows.json')} and {out}")
    return out


def cli() -> None:
    """The command line (see the module docstring)."""
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/Karma Medical wheelchair specifications.pdf"))


if __name__ == "__main__":
    cli()

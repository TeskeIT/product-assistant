"""PDF steps 1-2: read every table in a PDF and classify what kind of table it is.

Each table gets a kind, an orientation and the reason for the decision, so a
wrong classification can be traced to the rule that caused it.

Kinds:
    page_header     repeated document header (spec no., department, date)  -> metadata only
    variants        one entry per size/variant: item numbers, hand sizes, packaging
    dimensions      measurements per size (length, width ...)
    thickness       film thickness per glove zone
    requirements    test results against a norm (tear strength ...)
    standards       a list of standards (EN 455-1 ...)
    specifications  label | value pairs (material, colour, length ...)
    not_data        a diagram or label example that only looks like a table
    unknown         none of the rules matched: a human should look

Orientation:
    rows            one variant per row     (Hartmann reference-number table)
    columns         one variant per column  (Hartmann dimensions, Ansell product codes)

Usage:
    uv run python -m product_assistant.extract.pdf_tables "data/raw/Hartmann Peha-soft nitrile fino.pdf"
"""

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

# A size code, alone or followed by a hand-size range: "XS", "2XL", "M\n(7 – 8)", "S 6½ – 7", "XL (9.5 - 10)"
SIZE_CODE = re.compile(r"^\s*(XXS|XS|S|M|L|XL|XXL|XXXL|[2-4]XL)\b", re.IGNORECASE)
STANDARD = re.compile(r"^\s*(EN|ISO|ASTM|ANSI)\b", re.IGNORECASE)


@dataclass
class ClassifiedTable:
    page: int                       # 1-based
    index: int                      # 1-based, per page
    kind: str
    orientation: str | None
    reason: str
    rows: list[list[str]] = field(default_factory=list)


def clean(cell: object) -> str:
    """Cells come back as str or None; normalise to a stripped string."""
    return "" if cell is None else str(cell).strip()


def text_of(rows: list[list[str]]) -> str:
    return " ".join(c for row in rows for c in row).lower()


def is_size(cell: str) -> bool:
    return bool(SIZE_CODE.match(cell)) and len(cell) <= 20


def size_orientation(rows: list[list[str]]) -> tuple[str | None, int]:
    """Do sizes run down a column (one variant per row) or across a row (one per column)?

    Any column counts, not just the first: SW puts the item number first and the size second.
    """
    if not rows:
        return None, 0
    width = max(len(r) for r in rows)
    in_col = max(
        sum(is_size(r[j]) for r in rows[1:] if j < len(r)) for j in range(width)
    )
    in_row = max(sum(is_size(c) for c in r[1:]) for r in rows)
    if in_row >= 3 and in_row >= in_col:
        return "columns", in_row
    if in_col >= 3:
        return "rows", in_col
    return None, 0


def classify(rows: list[list[str]]) -> tuple[str, str | None, str]:
    """Return (kind, orientation, reason). Rules are checked in order; first match wins."""
    words = text_of(rows)
    header = " ".join(rows[0]).lower() if rows else ""
    orientation, n_sizes = size_orientation(rows)

    if not rows or not words.strip():
        return "not_data", None, "empty table"

    if "spec.-no" in words or ("department" in words and "date" in words):
        return "page_header", None, "contains 'Spec.-No.' / 'Department' + 'Date'"

    if "lot-no" in words or "expiry date" in words:
        return "not_data", None, "lot-number / expiry-date label example"

    if orientation:
        if any(k in words for k in ("reference", "item no", "product code", "article", "ref")):
            return "variants", orientation, f"{n_sizes} sizes in {orientation} + an item-number label"
        if any(k in words for k in ("length", "width", "mm")):
            return "dimensions", orientation, f"{n_sizes} sizes in {orientation} + length/width labels"
        return "variants", orientation, f"{n_sizes} sizes in {orientation}, no other label recognised"

    # The zones must be column headers. A table that merely has a "Palm Thickness" row
    # (Ansell, SW) is a specification table, not a thickness table.
    zones_in_header = sum(z in header for z in ("cuff", "palm", "finger"))
    if "thickness" in words and zones_in_header >= 2:
        return "thickness", "columns", "cuff/palm/finger as column headers + 'thickness'"

    if "norm requirement" in words or "force at break" in words or "tear strength" in words:
        return "requirements", None, "norm requirement / force at break"

    first_col = [row[0] for row in rows if row and row[0]]
    if first_col and sum(bool(STANDARD.match(c)) for c in first_col) >= len(first_col) * 0.8:
        return "standards", None, f"{len(first_col)} rows starting with EN/ISO/ASTM"

    two_col = [row for row in rows if len([c for c in row if c]) == 2]
    if len(two_col) >= 3 and len(two_col) >= len(rows) * 0.6:
        return "specifications", None, f"{len(two_col)} label | value rows"

    return "unknown", None, f"no rule matched (header: '{header[:40]}')"


def read_tables(pdf_path: Path) -> list[ClassifiedTable]:
    doc = pymupdf.open(pdf_path)
    result: list[ClassifiedTable] = []
    for page in doc:
        for i, table in enumerate(page.find_tables().tables, start=1):
            rows = [[clean(c) for c in row] for row in table.extract()]
            # Drop rows and columns that are completely empty
            rows = [r for r in rows if any(r)]
            if rows:
                keep = [j for j in range(len(rows[0])) if any(j < len(r) and r[j] for r in rows)]
                rows = [[r[j] if j < len(r) else "" for j in keep] for r in rows]
            kind, orientation, reason = classify(rows)
            result.append(ClassifiedTable(page.number + 1, i, kind, orientation, reason, rows))
    return result


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        path = Path(arg)
        tables = read_tables(path)
        print(f"\n=== {path.name}: {len(tables)} tables ===")
        for t in tables:
            orient = f" [{t.orientation}]" if t.orientation else ""
            first = " | ".join(c.replace("\n", " ") for c in t.rows[0])[:70] if t.rows else ""
            print(f"  p{t.page} t{t.index}: {t.kind:14}{orient:10} {t.reason}")
            print(f"            first row: {first}")

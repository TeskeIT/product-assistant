"""Steps 1-4 of the Excel parser: turn a messy sheet into clean rows.

1. Find the header rows by looking for known column names.
2. Combine multi-row headers into one name per column ("Dimensions / Palm width").
3. Resolve merged cells: every cell in a merged range gets the range's value.
4. Skip what isn't data: hidden columns, empty rows, subtotal and footer rows.

Every value keeps its cell coordinate, so it can become a SourceRef later.

Usage:
    uv run python -m product_assistant.extract.excel_rows data/synthetic/messy_catalogue.xlsx Gloves
"""

import sys
from dataclasses import dataclass
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

# Words that identify the header row, and the column that marks a real data row.
HEADER_MARKERS = {"item no.", "size"}
KEY_COLUMN = "Item no."
MAX_HEADER_SEARCH_ROWS = 20


@dataclass
class CellValue:
    value: object            # the raw cell value: str, int, float, datetime or None
    coordinate: str          # e.g. "G7"
    from_merge: bool = False  # True if the value was copied from a merged range


@dataclass
class SkippedRow:
    row: int
    reason: str
    text: str


def normalise(value: object) -> str:
    return str(value).strip().lower() if value is not None else ""


# ---------------------------------------------------------------------------
# Step 3 first: a lookup that resolves merged cells
# ---------------------------------------------------------------------------

def build_merge_map(ws: Worksheet) -> dict[str, str]:
    """Map every cell inside a merged range to the range's top-left cell."""
    merge_map: dict[str, str] = {}
    for rng in ws.merged_cells.ranges:
        top_left = f"{get_column_letter(rng.min_col)}{rng.min_row}"
        for row in range(rng.min_row, rng.max_row + 1):
            for col in range(rng.min_col, rng.max_col + 1):
                merge_map[f"{get_column_letter(col)}{row}"] = top_left
    return merge_map


def read_cell(ws: Worksheet, row: int, col: int, merge_map: dict[str, str]) -> CellValue:
    coordinate = f"{get_column_letter(col)}{row}"
    source = merge_map.get(coordinate, coordinate)
    return CellValue(
        value=ws[source].value,
        coordinate=coordinate,
        from_merge=source != coordinate,
    )


# ---------------------------------------------------------------------------
# Steps 1 and 2: header detection and combined column names
# ---------------------------------------------------------------------------

def find_header_row(ws: Worksheet) -> int:
    for row in range(1, min(ws.max_row, MAX_HEADER_SEARCH_ROWS) + 1):
        values = {normalise(c.value) for c in ws[row]}
        if HEADER_MARKERS <= values:
            return row
    raise ValueError(f"No header row with {sorted(HEADER_MARKERS)} in the first "
                     f"{MAX_HEADER_SEARCH_ROWS} rows of sheet '{ws.title}'")


def build_columns(
    ws: Worksheet, merge_map: dict[str, str]
) -> tuple[dict[int, str], int, list[str]]:
    """Return {column index: combined name}, the first data row, and hidden column letters."""
    first_header = find_header_row(ws)

    # Find the key column so we know where the header ends.
    key_col = next(
        c.column for c in ws[first_header] if normalise(c.value) == KEY_COLUMN.lower()
    )

    # Header rows continue until a row has a value in the key column (a real data row).
    header_rows = [first_header]
    row = first_header + 1
    while row <= ws.max_row:
        key_value = read_cell(ws, row, key_col, merge_map)
        if key_value.value is not None and not key_value.from_merge:
            break
        header_rows.append(row)
        row += 1
    first_data_row = row

    hidden = [letter for letter, dim in ws.column_dimensions.items() if dim.hidden]

    columns: dict[int, str] = {}
    for col in range(1, ws.max_column + 1):
        if get_column_letter(col) in hidden:
            continue
        parts: list[str] = []
        for r in header_rows:
            text = read_cell(ws, r, col, merge_map).value
            text = str(text).strip() if text is not None else ""
            if text and text not in parts:  # vertical merges repeat the same name
                parts.append(text)
        if parts:
            columns[col] = " / ".join(parts)
    return columns, first_data_row, hidden


# ---------------------------------------------------------------------------
# Step 4: read data rows, skipping what isn't data
# ---------------------------------------------------------------------------

def classify_non_data_row(texts: list[str]) -> str:
    joined = " ".join(texts).lower()
    if not texts:
        return "empty row"
    if "number of items" in joined or "total" in joined:
        return "subtotal or footer"
    return "no item number"


def read_rows(path: Path, sheet: str) -> tuple[list[dict[str, CellValue]], list[SkippedRow], dict]:
    wb = load_workbook(path)  # not read_only: merged ranges and comments need the full model
    ws = wb[sheet]
    merge_map = build_merge_map(ws)
    columns, first_data_row, hidden = build_columns(ws, merge_map)
    key_col = next(c for c, name in columns.items() if name == KEY_COLUMN)

    rows: list[dict[str, CellValue]] = []
    skipped: list[SkippedRow] = []
    for r in range(first_data_row, ws.max_row + 1):
        key = read_cell(ws, r, key_col, merge_map)
        if key.value is None:
            # Only look at the row's own cells, not values copied in from merges.
            own_texts = [
                str(ws.cell(row=r, column=c).value).strip()
                for c in columns
                if ws.cell(row=r, column=c).value is not None
            ]
            skipped.append(SkippedRow(r, classify_non_data_row(own_texts), " | ".join(own_texts)))
            continue
        rows.append({name: read_cell(ws, r, c, merge_map) for c, name in columns.items()})

    info = {
        "header_rows_end_before": first_data_row,
        "columns": list(columns.values()),
        "hidden_columns_skipped": hidden,
        "merged_ranges": len(ws.merged_cells.ranges),
    }
    return rows, skipped, info


# ---------------------------------------------------------------------------
# Transposed sheets: one column per product, one row per attribute
# ---------------------------------------------------------------------------

def read_transposed(
    path: Path, sheet: str, label_header: str = "attribute", name_column: str = "Model"
) -> tuple[list[dict[str, CellValue]], list[str]]:
    """Turn a sideways sheet into the same row format as read_rows.

    Finds the cell whose text is `label_header` (e.g. "Attribute"); the cells to its
    right are product names, the cells below it are attribute names. Each product
    column becomes one row dict: {name_column: header cell, attribute: value cell}.
    Returns the rows and a list of notes (hidden rows/columns skipped, empty columns).
    """
    wb = load_workbook(path)
    ws = wb[sheet]
    merge_map = build_merge_map(ws)
    notes: list[str] = []

    anchor = next(
        (c for r in ws.iter_rows(max_row=MAX_HEADER_SEARCH_ROWS) for c in r
         if normalise(c.value) == label_header.lower()),
        None,
    )
    if anchor is None:
        raise ValueError(f"No '{label_header}' cell in sheet '{sheet}'")

    hidden_cols = {letter for letter, d in ws.column_dimensions.items() if d.hidden}
    hidden_rows = {i for i, d in ws.row_dimensions.items() if d.hidden}

    # Attribute names down the anchor column, until the first empty cell
    attributes: dict[int, str] = {}
    r = anchor.row + 1
    while r <= ws.max_row and ws.cell(row=r, column=anchor.column).value is not None:
        if r in hidden_rows:
            notes.append(f"hidden row {r} skipped")
        else:
            attributes[r] = str(ws.cell(row=r, column=anchor.column).value).strip()
        r += 1

    rows: list[dict[str, CellValue]] = []
    for col in range(anchor.column + 1, ws.max_column + 1):
        letter = get_column_letter(col)
        header = read_cell(ws, anchor.row, col, merge_map)
        if header.value is None:
            continue
        if letter in hidden_cols:
            notes.append(f"hidden column {letter} skipped")
            continue
        row = {name_column: header}
        for attr_row, attr_name in attributes.items():
            row[attr_name] = read_cell(ws, attr_row, col, merge_map)
        rows.append(row)
    return rows, notes


# ---------------------------------------------------------------------------
# Try it
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    path = Path(sys.argv[1])
    sheet = sys.argv[2] if len(sys.argv) > 2 else "Gloves"
    rows, skipped, info = read_rows(path, sheet)

    print(f"Sheet '{sheet}': data starts at row {info['header_rows_end_before']}, "
          f"{info['merged_ranges']} merged ranges, hidden columns skipped: {info['hidden_columns_skipped']}")
    print("Columns:")
    for name in info["columns"]:
        print(f"  - {name}")

    print(f"\n{len(rows)} data rows:")
    for row in rows:
        parts = []
        for name in ("Item no.", "Product", "Size", "Dimensions / Palm width"):
            cell = row.get(name)
            if cell is None:
                continue
            mark = "*" if cell.from_merge else ""
            parts.append(f"{cell.value}{mark}")
        print(f"  {row['Item no.'].coordinate:>5}: " + " | ".join(str(p) for p in parts))
    print("  (* = value copied from a merged cell)")

    print(f"\n{len(skipped)} skipped rows:")
    for s in skipped:
        print(f"  row {s.row}: {s.reason}" + (f"  ->  {s.text}" if s.text else ""))

"""Read ruled tables (lines around every cell) by their geometry, and join a table that
is printed across two facing pages.

Why geometry: in a ruled table the drawn lines are the most reliable signal. PyMuPDF's
find_tables uses them, gets the grid right, and marks every cell covered by a merge.
Docling's layout model squashed or misplaced the merged rows of the Karma catalogue
(docs/failure_log.md, L1).

Why bands, not row numbers: the two halves of a spread do not have identical row lines.
One side can split a row the other does not (KM-BT10: "Min." / "Max." on the right only),
or draw a line at a different height (S-Ergo 115's seat plane angle). So each cell of
the key column (one per variant, e.g. nominal seat width) defines a vertical band, and
every column, on both pages, contributes the cell(s) in that band:
    - two or more cells lying inside the band: all of them (sub-rows, e.g. Min. and Max.)
    - otherwise: the cell that covers the band's middle (a merged cell gives its value
      to every variant it spans: "fill down" by geometry)
The right page is shifted by the difference between the two tables' first data rows.
"""

import re
from dataclasses import dataclass, field

import pymupdf

TOLERANCE = 2.0  # points: lines on facing pages differ by up to ~2 pt after the shift


@dataclass
class GridCell:
    page: int
    col: int
    text: str
    top: float
    bottom: float
    lines: list[str] = field(default_factory=list)  # the text as printed, line by line
    repaired: bool = False  # made by splitting a cell whose row lines were missing

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2


@dataclass
class RuledTable:
    page: int
    header: list[str]
    cells: list[GridCell]
    data_top: float  # top of the first data row, to line up facing pages


@dataclass
class JoinedRow:
    """One variant: column name -> the cell(s) that belong to it."""
    left_page: int
    right_page: int
    top: float
    bottom: float
    values: dict[str, list[GridCell]] = field(default_factory=dict)
    repaired: bool = False  # the row came from a split key cell: the grid around it is damaged
    notes: list[str] = field(default_factory=list)  # smaller repairs, e.g. a cut merged cell

    def text(self, column: str, joiner: str = " | ") -> str:
        return joiner.join(c.text for c in self.values.get(column, []))


def clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\n", " ")).strip()


def read_ruled_table(doc: pymupdf.Document, page_index: int) -> RuledTable:
    """The largest ruled table on the page; row 0 is the header."""
    page = doc[page_index]  # keep a reference: PyMuPDF tables need their page alive
    table = max(page.find_tables().tables, key=lambda t: t.row_count)
    grid = table.extract()
    cells = []
    for i in range(1, len(grid)):
        for j, text in enumerate(grid[i]):
            if text is None:  # covered by a merged cell above or to the left
                continue
            bbox = table.rows[i].cells[j]
            lines = [clean(line) for line in text.splitlines() if clean(line)]
            cells.append(GridCell(page_index + 1, j, clean(text), bbox[1], bbox[3], lines))
    return RuledTable(page_index + 1, [clean(h) for h in grid[0]], cells, table.rows[1].bbox[1])


def cells_for_band(table: RuledTable, col: int, top: float, bottom: float, shift: float) -> list[GridCell]:
    column = [c for c in table.cells if c.col == col]
    inside = [c for c in column
              if c.top - shift >= top - TOLERANCE and c.bottom - shift <= bottom + TOLERANCE]
    if len(inside) >= 2:
        return sorted(inside, key=lambda c: c.top)
    middle = (top + bottom) / 2
    return [c for c in column if c.top - shift <= middle <= c.bottom - shift][:1]


def continuation(table: RuledTable, empty: GridCell, block: tuple[float, float] | None,
                 shift: float = 0.0) -> GridCell | None:
    """The filled cell that an empty piece belongs to. A stray line can cut a merged cell
    in two and the cut-off piece comes out empty (S-Ergo 115 on page 3). The piece can
    belong to the cell above or below it: Flexx's backrest height lost its top piece,
    which then sat right under KM-1500's 380. Merged cells do not cross product
    boundaries, so take the neighbour inside the same product block (block = top and
    bottom of the row's product cell, on the left page); if both are, the one above.
    Only safe where a real missing value is printed, here as "-"."""
    column = [c for c in table.cells if c.col == empty.col]

    def neighbour(cell: GridCell, direction: int) -> GridCell | None:
        """The first filled cell touching `cell` above (-1) or below (+1), through empty pieces."""
        for c in column:
            touching = (abs(c.bottom - cell.top) <= TOLERANCE if direction < 0
                        else abs(c.top - cell.bottom) <= TOLERANCE)
            if touching and c is not cell:
                return c if c.text else neighbour(c, direction)
        return None

    candidates = [c for c in (neighbour(empty, -1), neighbour(empty, +1)) if c is not None]
    if block is None or not candidates:
        return candidates[0] if candidates else None

    def overlap(c: GridCell) -> float:
        return min(c.bottom - shift, block[1]) - max(c.top - shift, block[0])

    inside = [c for c in candidates if overlap(c) > TOLERANCE]
    return inside[0] if inside else None


SINGLE_NUMBER = re.compile(r"^\d+(?:[.,]\d+)?$")


def key_bands(cells: list[GridCell], notes: list[str]) -> list[GridCell]:
    """One band per key cell. A key cell whose lines are each a single number is really
    several rows whose lines PyMuPDF did not find (KM-5000: '460 / 425 / 460' in one
    cell): split it into equal parts and say so. A wrapped list such as
    '560/610/ 660/710/760' is one row and stays whole."""
    bands = []
    for c in sorted(cells, key=lambda c: c.top):
        if len(c.lines) >= 2 and all(SINGLE_NUMBER.match(line) for line in c.lines):
            step = (c.bottom - c.top) / len(c.lines)
            notes.append(f"p{c.page}: key cell '{c.text}' at y={c.top:.0f} split into {len(c.lines)} rows "
                         f"(no row lines found inside it)")
            bands += [GridCell(c.page, c.col, line, c.top + k * step, c.top + (k + 1) * step, [line],
                               repaired=True)
                      for k, line in enumerate(c.lines)]
        else:
            bands.append(c)
    return bands


def join_halves(left: RuledTable, right: RuledTable, key_column: str,
                block_column: str = "Product Name") -> tuple[list[JoinedRow], list[str]]:
    """Join a table printed across two facing pages; one row per cell of key_column.

    Returns the rows and a list of problems: a column with no cell for a band, a
    right-page cell that no band used (a sign the halves do not line up), or a key
    cell that had to be split into rows.
    """
    key = next((i for i, h in enumerate(left.header) if h.lower().startswith(key_column.lower())), None)
    if key is None:
        raise ValueError(f"page {left.page}: no column starting with {key_column!r} in {left.header}")
    shift = right.data_top - left.data_top
    block_col = next((i for i, h in enumerate(left.header) if h.lower().startswith(block_column.lower())), None)
    rows, problems, used = [], [], set()
    for band in key_bands([c for c in left.cells if c.col == key], problems):
        row = JoinedRow(left.page, right.page, band.top, band.bottom, repaired=band.repaired)
        product = cells_for_band(left, block_col, band.top, band.bottom, 0.0) if block_col is not None else []
        block = (product[0].top, product[0].bottom) if product and product[0].text else None
        for table, offset in ((left, 0.0), (right, shift)):
            for col, name in enumerate(table.header):
                if table is left and col == key:
                    row.values[name] = [band]  # the band itself: after a split, the one value
                    continue
                found = cells_for_band(table, col, band.top, band.bottom, offset)
                if found and all(c.text == "" for c in found):
                    above = continuation(table, found[0], block, offset)
                    if above is not None:
                        row.notes.append(f"p{table.page} '{name}': empty cell taken as part of "
                                         f"'{above.text}' next to it (a line cut a merged cell)")
                        if table is right:
                            used.update(id(c) for c in found)
                        found = [above]
                if not found:
                    problems.append(f"p{table.page} '{name}': no cell for the row at y={band.top:.0f} ({band.text})")
                row.values[name] = found
                if table is right:
                    used.update(id(c) for c in found)
        rows.append(row)
    for c in right.cells:
        if id(c) not in used:
            problems.append(f"p{right.page} '{right.header[c.col]}': cell '{c.text}' at y={c.top:.0f} belongs to no row")
    return rows, problems


def flag_block(rows: list[JoinedRow], column: str) -> None:
    """Spread the 'repaired' flag to every row that shares its cell in `column` (e.g. the
    product name): a damaged grid is rarely damaged in just the rows that were split
    (KM-5000's caster cell was cut through in the row above the split)."""
    damaged = {id(c) for r in rows if r.repaired for c in r.values.get(column, [])}
    for r in rows:
        if any(id(c) in damaged for c in r.values.get(column, [])):
            r.repaired = True

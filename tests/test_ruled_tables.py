"""Tests for reading ruled tables by geometry and joining facing pages (extract/ruled_tables.py),
and a regression test on the Karma Medical catalogue (extract/karma.py)."""

import json
from pathlib import Path

import pytest

from product_assistant.extract.ruled_tables import GridCell, RuledTable, flag_block, join_halves

H = 16.0  # row height in points


def cell(page, col, text, row, rows=1, lines=None):
    return GridCell(page, col, text, 100 + row * H, 100 + (row + rows) * H, lines or [text])


def left_table(cells):
    return RuledTable(1, ["Product Name", "Nominal seat width (mm)", "Nominal seat depth (mm)"], cells, 100.0)


def right_table(cells, shift=0.0):
    for c in cells:
        c.top += shift
        c.bottom += shift
    return RuledTable(2, ["Total mass (kg)", "Overall width (mm)"], cells, 100.0 + shift)


def texts(rows, column):
    return [r.text(column) for r in rows]


def test_merged_cells_fill_down_and_halves_join_by_position_with_a_shift():
    left = left_table([cell(1, 0, "Ergo", 0, rows=3),
                       cell(1, 1, "410", 0), cell(1, 1, "460", 1), cell(1, 1, "510", 2),
                       cell(1, 2, "435", 0, rows=3)])
    right = right_table([cell(2, 0, "9.9", 0), cell(2, 0, "10.1", 1), cell(2, 0, "10.4", 2),
                         cell(2, 1, "565", 0, rows=2), cell(2, 1, "665", 2)], shift=1.8)
    rows, problems = join_halves(left, right, "Nominal seat width")
    assert problems == []
    assert texts(rows, "Nominal seat width (mm)") == ["410", "460", "510"]
    assert texts(rows, "Nominal seat depth (mm)") == ["435"] * 3          # filled down
    assert texts(rows, "Total mass (kg)") == ["9.9", "10.1", "10.4"]      # joined across the shift
    assert texts(rows, "Overall width (mm)") == ["565", "565", "665"]


def test_sub_rows_on_one_page_are_all_kept():
    left = left_table([cell(1, 0, "KM-BT10", 0, rows=2), cell(1, 1, "560/610", 0, rows=2),
                       cell(1, 2, "460", 0, rows=2)])
    right = right_table([cell(2, 0, "31", 0, rows=2), cell(2, 1, "Min.780", 0), cell(2, 1, "Max.980", 1)])
    rows, problems = join_halves(left, right, "Nominal seat width")
    assert problems == []
    assert texts(rows, "Overall width (mm)") == ["Min.780 | Max.980"]


def test_a_right_cell_no_row_uses_is_reported():
    left = left_table([cell(1, 0, "A", 0), cell(1, 1, "400", 0), cell(1, 2, "420", 0)])
    right = right_table([cell(2, 0, "9.0", 0), cell(2, 1, "600", 0), cell(2, 1, "650", 5)])
    _, problems = join_halves(left, right, "Nominal seat width")
    assert any("'650'" in p and "belongs to no row" in p for p in problems)


def test_key_cell_hiding_several_rows_is_split_and_the_block_flagged():
    left = left_table([cell(1, 0, "KM-5000", 0, rows=4),
                       cell(1, 1, "425", 0), cell(1, 1, "460 425 460", 1, rows=3, lines=["460", "425", "460"]),
                       cell(1, 2, "420", 0), cell(1, 2, "470", 1), cell(1, 2, "420", 2), cell(1, 2, "470", 3)])
    right = right_table([cell(2, 0, t, i) for i, t in enumerate(["18.7", "19.0", "21.3", "21.6"])]
                        + [cell(2, 1, "660", 0, rows=4)])
    rows, problems = join_halves(left, right, "Nominal seat width")
    flag_block(rows, "Product Name")
    assert texts(rows, "Nominal seat width (mm)") == ["425", "460", "425", "460"]
    assert texts(rows, "Nominal seat depth (mm)") == ["420", "470", "420", "470"]
    assert texts(rows, "Total mass (kg)") == ["18.7", "19.0", "21.3", "21.6"]
    assert any("split into 3 rows" in p for p in problems)
    assert all(r.repaired for r in rows)  # the whole product block, not only the split rows


def test_a_wrapped_list_in_a_key_cell_is_not_split():
    left = left_table([cell(1, 0, "KM-BT10", 0), cell(1, 1, "560/610/ 660/710/760", 0,
                                                     lines=["560/610/", "660/710/760"]),
                       cell(1, 2, "460", 0)])
    right = right_table([cell(2, 0, "31", 0), cell(2, 1, "780", 0)])
    rows, _ = join_halves(left, right, "Nominal seat width")
    assert len(rows) == 1


@pytest.mark.parametrize(("cut_piece_row", "expected"), [
    (1, "435"),   # cut at the bottom of a merged cell: belongs to the cell above (same product)
    (2, "430"),   # cut at the top of the next product's cell: belongs to the cell below
])
def test_a_cut_merged_cell_joins_the_neighbour_in_the_same_product(cut_piece_row, expected):
    # Product A has rows 0-1, product B rows 2-3. Depth: A's 435 and B's 430 are merged
    # cells; a stray line cut an empty piece off one of them.
    depth = ([cell(1, 2, "435", 0), cell(1, 2, "", 1), cell(1, 2, "430", 2, rows=2)] if cut_piece_row == 1
             else [cell(1, 2, "435", 0, rows=2), cell(1, 2, "", 2), cell(1, 2, "430", 3)])
    left = left_table([cell(1, 0, "A", 0, rows=2), cell(1, 0, "B", 2, rows=2)]
                      + [cell(1, 1, w, i) for i, w in enumerate(["400", "450", "400", "450"])] + depth)
    right = right_table([cell(2, 0, "9", i) for i in range(4)] + [cell(2, 1, "600", i) for i in range(4)])
    rows, _ = join_halves(left, right, "Nominal seat width")
    assert rows[cut_piece_row].text("Nominal seat depth (mm)") == expected
    assert rows[cut_piece_row].notes and not rows[cut_piece_row].repaired


# --- Regression on the real catalogue --------------------------------------------

PROJECT = Path(__file__).resolve().parent.parent
KARMA = PROJECT / "data" / "raw" / "Karma Medical wheelchair specifications.pdf"


def test_karma_grid_regression():
    if not KARMA.exists():
        pytest.skip("PDF not present (data/ is not in Git)")
    from product_assistant.evaluate.extraction import evaluate_grid
    from product_assistant.extract.karma import read_karma

    rows, problems = read_karma(KARMA)
    key = json.loads((PROJECT / "answer_keys" / "karma_grid_sample.json").read_text(encoding="utf-8"))
    result = evaluate_grid(rows, key)
    assert len(rows) == 169
    assert result["variants_missing"] == 0
    assert result["correct"] >= 460, f"grid values dropped: {result['correct']}/{result['total']}"
    # every remaining error must be in a row the reader flagged itself
    assert all("[flagged for review]" in w for w in result["wrong"])
    assert problems == ["p5: key cell '460 425 460' at y=704 split into 3 rows (no row lines found inside it)"]
    assert [r["seat_width"] for r in rows if r["_needs_review"]] == ["425", "460", "425", "460"]

"""Generate a deliberately messy supplier catalogue (.xlsx) plus an answer key (.json).

The values come from the public data sheets used in Stage 1 (Hartmann, SW, Ansell,
Quickie, Karma Medical). The mess is injected on purpose and listed in the answer key
under "expected_issues", so an extraction pipeline can be scored against known truth.

Usage:
    uv run tools/make_messy_catalogue.py            # writes to data/synthetic/
    uv run tools/make_messy_catalogue.py out_dir    # writes to another folder
"""

import json
import sys
from datetime import date
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# ---------------------------------------------------------------------------
# Ground truth: one dict per variant, normalised to metric units.
# This is what a perfect extraction should produce.
# ---------------------------------------------------------------------------

GLOVES = [
    # manufacturer, product, colour, length_mm, palm_thickness_mm
    {
        "manufacturer": "PAUL HARTMANN AG",
        "product": "Peha-soft nitrile fino",
        "colour": "purple",
        "length_mm": 240,
        "palm_thickness_mm": 0.07,
        "variants": [
            # item_number, size, palm_width_mm, per_box, boxes_per_case
            ("942 195/4", "XS", 80, 150, 10),
            ("942 196/4", "S", 85, 150, 10),
            ("942 197/4", "M", 95, 150, 10),
            ("942 198/4", "L", 106, 150, 10),
            ("942 199/4", "XL", 115, 150, 10),
        ],
    },
    {
        "manufacturer": "SW",
        "product": "EcoTek PF-95BK",
        "colour": "black",
        "length_mm": 242,
        "palm_thickness_mm": 0.13,
        "variants": [
            ("N716882", "S", 89, 100, 10),
            ("N716883", "M", 98, 100, 10),
            ("N716884", "L", 108, 100, 10),
            ("N716885", "XL", 116, 100, 10),
            ("N716886", "2XL", 126, 100, 10),
        ],
    },
    {
        "manufacturer": "Ansell",
        "product": "Microflex 92-134",
        "colour": "blue",
        "length_mm": 240,
        "palm_thickness_mm": 0.07,
        "variants": [
            # Ansell's sheet gives no palm width -> None (a real gap, not an error)
            ("92134060", "XS", None, 100, 10),
            ("92134070", "S", None, 100, 10),
            ("92134080", "M", None, 100, 10),
            ("92134090", "L", None, 100, 10),
            ("92134100", "XL", None, 100, 10),
            ("92134110", "XXL", None, 90, 10),  # the XXL exception from the prose
        ],
    },
]

DISCONTINUED = [
    # Older Hartmann line; must NOT end up among active products.
    ("942 216/2", "Peha-soft nitrile white", "S", 100),
    ("942 217/2", "Peha-soft nitrile white", "M", 100),
    ("942 218/2", "Peha-soft nitrile white", "L", 100),
]

WHEELCHAIRS = [
    # Truth per model column on the transposed sheet (metric, normalised).
    {
        "model": "Quickie Q6 Edge 3",
        "manufacturer": "Sunrise Medical",
        "max_user_weight_kg": 136,
        "total_mass_kg": {"kind": "max", "value": 176.3},
        "overall_width_mm": 622,
        "overall_length_mm": 820,
        "seat_width_mm": None,
        "turning_radius_mm": 521,
        "max_speed_kmh": {"kind": "up_to", "value": 10},
    },
    {
        "model": "Ergo Lite (seat width 400)",
        "manufacturer": "Karma Medical",
        "max_user_weight_kg": 100,
        "total_mass_kg": {"kind": "exact", "value": 8.6},
        "overall_width_mm": 560,
        "overall_length_mm": {"kind": "range", "min": 962, "max": 970},
        "seat_width_mm": 400,
        "turning_radius_mm": None,
        "max_speed_kmh": None,
    },
    {
        "model": "Ergo Lite (seat width 450)",
        "manufacturer": "Karma Medical",
        "max_user_weight_kg": 100,
        "total_mass_kg": {"kind": "exact", "value": 8.8},
        "overall_width_mm": 610,
        "overall_length_mm": {"kind": "range", "min": 962, "max": 970},
        "seat_width_mm": 450,
        "turning_radius_mm": None,
        "max_speed_kmh": None,
    },
]

# ---------------------------------------------------------------------------
# Styling helpers
# ---------------------------------------------------------------------------

BOLD = Font(bold=True)
TITLE = Font(bold=True, size=16)
HEADER_FILL = PatternFill("solid", fgColor="D9E1F2")
GROUP_FILL = PatternFill("solid", fgColor="B4C6E7")
SUBTOTAL_FILL = PatternFill("solid", fgColor="F2F2F2")
THIN = Side(style="thin", color="999999")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)


def style_header(ws, row: int, first_col: int, last_col: int, fill=HEADER_FILL) -> None:
    for c in range(first_col, last_col + 1):
        cell = ws.cell(row=row, column=c)
        cell.font = BOLD
        cell.fill = fill
        cell.alignment = CENTER
        cell.border = BOX


# ---------------------------------------------------------------------------
# Sheet builders
# ---------------------------------------------------------------------------

def build_info_sheet(wb: Workbook) -> None:
    ws = wb.active
    ws.title = "Info"
    ws["A1"] = "MedSupply Nordic AB - Product catalogue"
    ws["A1"].font = TITLE
    ws["A3"] = "Catalogue version:"
    ws["B3"] = "2026-01"
    ws["A4"] = "Prices valid until:"
    ws["B4"] = "31.12.2026"  # European date format, as text
    ws["A6"] = "Notes"
    ws["A6"].font = BOLD
    ws["A7"] = "Dimensions are nominal. Palm width measured per EN 455-2."
    ws["A8"] = "Sizes 2XL/XXL may ship in smaller dispensers - see product sheet."
    ws["A9"] = "Discontinued items are listed on a separate sheet for reference only."
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 14


def build_gloves_sheet(wb: Workbook) -> list[str]:
    """Product -> size rows, with a two-row grouped header and lots of mess."""
    ws = wb.create_sheet("Gloves")
    issues: list[str] = []

    # Title block above the table (the table does not start at A1)
    ws["A1"] = "EXAMINATION GLOVES"
    ws["A1"].font = TITLE
    ws["A2"] = "Price list 2026 - all prices excl. VAT"
    # Row 3 intentionally empty

    # Two-row header with merged group cells
    top = 4
    sub = 5
    headers_top = [
        ("Manufacturer", 1, 1),
        ("Product", 2, 2),
        ("Item no.", 3, 3),
        ("Size", 4, 4),
        ("Colour", 5, 5),
        ("Dimensions", 6, 8),
        ("Packaging", 9, 10),
        ("Valid from", 11, 11),
        ("Internal cost (SEK)", 12, 12),
    ]
    for text, c1, c2 in headers_top:
        ws.cell(row=top, column=c1, value=text)
        if c2 > c1:
            ws.merge_cells(start_row=top, start_column=c1, end_row=top, end_column=c2)
        else:
            ws.merge_cells(start_row=top, start_column=c1, end_row=sub, end_column=c1)
    sub_headers = {
        6: "Length (mm)",
        7: "Palm width",       # no unit in header: units live in the cells
        8: "Thickness palm",
        9: "Per box",
        10: "Boxes / case",
    }
    for c, text in sub_headers.items():
        ws.cell(row=sub, column=c, value=text)
    style_header(ws, top, 1, 12, GROUP_FILL)
    style_header(ws, sub, 1, 12)
    issues.append("Gloves: table starts at row 4, not A1; rows 1-2 are a title block")
    issues.append("Gloves: two-row header; 'Dimensions' and 'Packaging' are merged group headers")

    row = sub + 1
    sku_total = 0
    for p_index, prod in enumerate(GLOVES):
        first_row = row
        for v_index, (item, size, width, per_box, per_case) in enumerate(prod["variants"]):
            ws.cell(row=row, column=1, value=prod["manufacturer"])
            ws.cell(row=row, column=2, value=prod["product"])
            ws.cell(row=row, column=3, value=item)
            ws.cell(row=row, column=5, value=prod["colour"].capitalize())

            # --- Size: mostly codes, one written out in full
            if prod["manufacturer"] == "SW" and size == "M":
                ws.cell(row=row, column=4, value="Medium")
                issues.append("Gloves: SW size 'M' written as 'Medium'")
            else:
                ws.cell(row=row, column=4, value=size)

            # --- Length: a real number for most, text for SW
            if prod["manufacturer"] == "SW":
                ws.cell(row=row, column=6, value=f"{prod['length_mm']}")
            else:
                ws.cell(row=row, column=6, value=prod["length_mm"])

            # --- Palm width: a different format per manufacturer
            if width is None:
                pass  # genuinely unknown (Ansell does not publish it)
            elif prod["manufacturer"] == "PAUL HARTMANN AG":
                ws.cell(row=row, column=7, value=f"{width} mm")
            elif prod["manufacturer"] == "SW" and size == "M":
                ws.cell(row=row, column=7, value=f"{width / 10:.1f} cm")
            elif prod["manufacturer"] == "SW":
                inches = round(width / 25.4, 1)
                ws.cell(row=row, column=7, value=f'{inches}"')
            else:
                ws.cell(row=row, column=7, value=width)

            # --- Thickness: Swedish decimal comma, as text
            thickness = f"{prod['palm_thickness_mm']:.2f}".replace(".", ",") + " mm"
            ws.cell(row=row, column=8, value=thickness)

            # --- Packaging
            ws.cell(row=row, column=9, value=per_box)
            ws.cell(row=row, column=10, value=per_case)

            # --- Valid from: a real date for some, text for others
            if p_index == 0:
                ws.cell(row=row, column=11, value=date(2026, 1, 15)).number_format = "yyyy-mm-dd"
            else:
                ws.cell(row=row, column=11, value="2026-01-15")

            # --- Hidden internal cost column (must not leak into product data)
            ws.cell(row=row, column=12, value=round(40 + 3.5 * v_index + 10 * p_index, 2))

            for c in range(1, 13):
                ws.cell(row=row, column=c).border = BOX
            row += 1
            sku_total += 1

        # Merge manufacturer and product name vertically over the product's rows
        last_row = row - 1
        for c in (1, 2, 5):
            ws.merge_cells(start_row=first_row, start_column=c, end_row=last_row, end_column=c)
            ws.cell(row=first_row, column=c).alignment = Alignment(vertical="center")

        # Subtotal row after each product
        ws.cell(row=row, column=2, value=f"Number of items: {len(prod['variants'])}")
        for c in range(1, 13):
            ws.cell(row=row, column=c).fill = SUBTOTAL_FILL
        row += 1
        # Empty spacer row between products
        row += 1

    issues.append("Gloves: manufacturer, product and colour are merged vertically across size rows")
    issues.append("Gloves: a 'Number of items: N' subtotal row and an empty row follow each product")
    issues.append("Gloves: Hartmann palm width as text with unit ('80 mm')")
    issues.append("Gloves: SW palm width in inches ('3.5\"') except size M in cm ('9.8 cm')")
    issues.append("Gloves: SW length stored as text, not a number")
    issues.append("Gloves: Ansell has no palm width (empty cells; a real gap, not an error)")
    issues.append("Gloves: palm thickness uses a decimal comma and unit, as text ('0,07 mm')")
    issues.append("Gloves: 'Valid from' is a real date for Hartmann, text for the others")
    issues.append("Gloves: Ansell XXL has 90 per box, unlike the other Ansell sizes (100)")

    # Injected error: an exact duplicate of the Ansell M row, placed after the table
    ws.cell(row=row, column=1, value="Ansell")
    ws.cell(row=row, column=2, value="Microflex 92-134")
    ws.cell(row=row, column=3, value="92134080")
    ws.cell(row=row, column=4, value="M")
    ws.cell(row=row, column=5, value="Blue")
    ws.cell(row=row, column=6, value=240)
    ws.cell(row=row, column=8, value="0,07 mm")
    ws.cell(row=row, column=9, value=100)
    ws.cell(row=row, column=10, value=10)
    ws.cell(row=row, column=11, value="2026-01-15")
    ws.cell(row=row, column=12, value=57.0)
    issues.append("Gloves: duplicate row for item 92134080 (Ansell M) after the last product")
    row += 2

    ws.cell(row=row, column=1, value=f"Total SKUs: {sku_total}")
    ws.cell(row=row, column=1).font = BOLD
    issues.append("Gloves: a 'Total SKUs' footer row below the table")

    # A cell comment carrying information
    ws.cell(row=sub + 1, column=5).comment = Comment(
        "Purple, not violet - confirmed by supplier 2025-03.", "Product team"
    )
    issues.append("Gloves: a cell comment on Hartmann's colour")

    # Hide the internal cost column
    ws.column_dimensions["L"].hidden = True
    issues.append("Gloves: hidden column L 'Internal cost (SEK)' must not be treated as product data")

    widths = [18, 24, 12, 9, 10, 12, 12, 14, 9, 11, 12, 12]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "C6"
    return issues


def build_wheelchair_sheet(wb: Workbook) -> list[str]:
    """Transposed layout: one column per model, one row per attribute."""
    ws = wb.create_sheet("Wheelchairs")
    issues: list[str] = []

    ws["A1"] = "WHEELCHAIRS - technical comparison"
    ws["A1"].font = TITLE

    header_row = 3
    ws.cell(row=header_row, column=1, value="Attribute")
    for i, chair in enumerate(WHEELCHAIRS, start=2):
        ws.cell(row=header_row, column=i, value=chair["model"])
    style_header(ws, header_row, 1, 1 + len(WHEELCHAIRS))

    # Raw cell text per attribute and model (mixed units and notations on purpose)
    rows = [
        ("Manufacturer", ["Sunrise Medical", "Karma Medical", "Karma Medical"]),
        ("Max. user weight", ["300 lbs", "100 kg", "100"]),
        ("Total mass", ["< 176,3 kg", "8.6", "8.8 kg"]),
        ("Overall width", ["24.4 in", "560 mm", "56 cm"]),
        ("Overall length", ["820 mm", "962 - 970", "962-970 mm"]),
        ("Seat width", ["n/a", "400", "450"]),
        ("Turning radius", ["521 mm", "", "-"]),
        ("Max speed", ["up to 10 km/h", None, None]),
        ("Wheels (caster / rear)", ["6 in / 14 in", "6 / 14", '6" x 14"']),
    ]
    for r, (label, values) in enumerate(rows, start=header_row + 1):
        ws.cell(row=r, column=1, value=label).font = BOLD
        for c, v in enumerate(values, start=2):
            if v is not None:
                ws.cell(row=r, column=c, value=v)
        for c in range(1, 2 + len(WHEELCHAIRS)):
            ws.cell(row=r, column=c).border = BOX

    ws.column_dimensions["A"].width = 24
    for c in range(2, 2 + len(WHEELCHAIRS)):
        ws.column_dimensions[get_column_letter(c)].width = 26

    issues.append("Wheelchairs: transposed layout - models are columns, attributes are rows")
    issues.append("Wheelchairs: units vary per cell: lbs/kg, in/mm/cm, or no unit at all")
    issues.append("Wheelchairs: Quickie total mass '< 176,3 kg' is an upper bound with a decimal comma")
    issues.append("Wheelchairs: ranges written '962 - 970' and '962-970 mm'")
    issues.append("Wheelchairs: three kinds of missing value: 'n/a', '-', and empty")
    issues.append("Wheelchairs: wheel sizes in three notations ('6 in / 14 in', '6 / 14', '6\" x 14\"')")
    return issues


def build_discontinued_sheet(wb: Workbook) -> list[str]:
    ws = wb.create_sheet("Discontinued")
    ws["A1"] = "Discontinued - for reference only, do not order"
    ws["A1"].font = BOLD
    headers = ["Item no.", "Product", "Size", "Per box"]
    for c, h in enumerate(headers, start=1):
        ws.cell(row=3, column=c, value=h)
    style_header(ws, 3, 1, len(headers))
    for r, (item, product, size, per_box) in enumerate(DISCONTINUED, start=4):
        for c, v in enumerate((item, product, size, per_box), start=1):
            ws.cell(row=r, column=c, value=v)
    for c, w in enumerate([12, 26, 8, 9], start=1):
        ws.column_dimensions[get_column_letter(c)].width = w
    return ["Discontinued: a separate sheet whose items must not be treated as active products"]


# ---------------------------------------------------------------------------
# Answer key
# ---------------------------------------------------------------------------

def build_answer_key(issues: list[str]) -> dict:
    gloves = []
    for prod in GLOVES:
        for item, size, width, per_box, per_case in prod["variants"]:
            gloves.append({
                "item_number": item,
                "manufacturer": prod["manufacturer"],
                "product": prod["product"],
                "size": size,
                "colour": prod["colour"],
                "length_mm": prod["length_mm"],
                "palm_width_mm": width,
                "palm_thickness_mm": prod["palm_thickness_mm"],
                "per_box": per_box,
                "boxes_per_case": per_case,
            })
    return {
        "description": "Ground truth for data/synthetic/messy_catalogue.xlsx",
        "notes": [
            "Values are normalised to metric units.",
            "Palm widths given in inches were rounded in the sheet (one decimal); "
            "compare with a tolerance of +/- 1.5 mm.",
            "Discontinued items must not appear among active products.",
            "The duplicate Ansell M row must produce one variant, not two.",
        ],
        "active_glove_variants": gloves,
        "discontinued_item_numbers": [d[0] for d in DISCONTINUED],
        "wheelchairs": WHEELCHAIRS,
        "expected_issues": issues,
    }


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    build_info_sheet(wb)
    issues = build_gloves_sheet(wb)
    issues += build_wheelchair_sheet(wb)
    issues += build_discontinued_sheet(wb)

    xlsx_path = out_dir / "messy_catalogue.xlsx"
    key_path = out_dir / "messy_catalogue_answer_key.json"
    wb.save(xlsx_path)
    key_path.write_text(
        json.dumps(build_answer_key(issues), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote {xlsx_path}")
    print(f"Wrote {key_path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/synthetic"))

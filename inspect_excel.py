import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

path = Path(sys.argv[1])

# 1. The naive way: pandas, as most tutorials show it
print("=== pandas.read_excel (naive) ===")
df = pd.read_excel(path, sheet_name="Gloves")
print(df.head(12).to_string())

# 2. The low-level way: openpyxl shows what's really in the workbook
print("\n=== openpyxl: structure ===")
wb = load_workbook(path)
for ws in wb.worksheets:
    hidden = [c for c, d in ws.column_dimensions.items() if d.hidden]
    print(f"\nSheet '{ws.title}': used range {ws.dimensions}, "
          f"state={ws.sheet_state}, hidden columns={hidden}")
    print(f"  merged ranges: {[str(r) for r in ws.merged_cells.ranges][:8]}")
    for row in ws.iter_rows():
        for cell in row:
            if cell.comment:
                print(f"  comment at {cell.coordinate}: {cell.comment.text!r}")
            if cell.value is not None and cell.data_type == "d":
                print(f"  real date at {cell.coordinate}: {cell.value}")
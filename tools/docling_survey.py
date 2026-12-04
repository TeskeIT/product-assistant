"""Survey: what Docling makes of each PDF, next to our PyMuPDF table reader.

    uv add docling
    uv run tools/docling_survey.py                      # all PDFs in data/raw
    uv run tools/docling_survey.py "data/raw/Karma Medical wheelchair specifications.pdf"

The first run downloads Docling's layout and table models from Hugging Face (a few
hundred MB, once). OCR is off: these PDFs have real text, so OCR would only add time.

For each PDF it writes data/docling/<stem>/:
    document.md        the whole document as Markdown, in Docling's reading order
    table_<n>.csv      each table as a grid; a merged cell's text is repeated in every
                       row and column it spans
    table_<n>.cells.json  every cell with its row and column span, to see the merges
    summary.json       counts and timings
and prints a comparison with pdf_tables.read_tables (PyMuPDF).
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # import the project's modules

from pdf_tables import read_tables  # noqa: E402

RAW = Path("data/raw")
OUT = Path("data/docling")


def make_converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    options.table_structure_options.mode = TableFormerMode.ACCURATE
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


def survey(pdf: Path, converter) -> dict:
    out = OUT / pdf.stem
    out.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    result = converter.convert(pdf)
    seconds = time.perf_counter() - started
    doc = result.document
    (out / "document.md").write_text(doc.export_to_markdown(), encoding="utf-8")

    tables = []
    for n, table in enumerate(doc.tables, start=1):
        df = table.export_to_dataframe(doc=doc)
        df.to_csv(out / f"table_{n}.csv", index=False, encoding="utf-8")
        cells = [{"row": c.start_row_offset_idx, "col": c.start_col_offset_idx,
                  "row_span": c.row_span, "col_span": c.col_span,
                  "header": bool(c.column_header), "text": c.text}
                 for c in table.data.table_cells]
        (out / f"table_{n}.cells.json").write_text(json.dumps(cells, indent=1, ensure_ascii=False),
                                                   encoding="utf-8")
        tables.append({
            "n": n,
            "page": table.prov[0].page_no if table.prov else None,
            "rows": table.data.num_rows, "cols": table.data.num_cols,
            "merged_cells": sum(1 for c in cells if c["row_span"] > 1 or c["col_span"] > 1),
            "header": [str(h) for h in df.columns][:6],
        })

    summary = {"pdf": pdf.name, "pages": len(doc.pages), "seconds": round(seconds, 1), "tables": tables}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def compare(pdf: Path, summary: dict) -> None:
    print(f"\n===== {pdf.name}  ({summary['pages']} pages, Docling {summary['seconds']} s)")
    print("  PyMuPDF (pdf_tables):")
    for t in read_tables(pdf):
        cols = max((len(r) for r in t.rows), default=0)
        print(f"    p{t.page} {t.kind:14} {len(t.rows):>3} rows x {cols:>2} cols")
    print("  Docling:")
    for t in summary["tables"]:
        header = " | ".join(h.replace("\n", " ")[:22] for h in t["header"])
        print(f"    p{t['page']} table {t['n']:>2}: {t['rows']:>3} rows x {t['cols']:>2} cols, "
              f"{t['merged_cells']:>3} merged cells   [{header}]")


def main(pdfs: list[Path]) -> None:
    converter = make_converter()
    for pdf in pdfs:
        compare(pdf, survey(pdf, converter))
    print(f"\nFiles in {OUT}/<document>/: document.md, table_<n>.csv, table_<n>.cells.json")


if __name__ == "__main__":
    main([Path(a) for a in sys.argv[1:]] or sorted(RAW.glob("*.pdf")))

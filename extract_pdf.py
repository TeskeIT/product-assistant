import sys
from pathlib import Path

import pymupdf


def main(pdf_path: Path, out_path: Path) -> None:
    doc = pymupdf.open(pdf_path)
    lines: list[str] = [f"{pdf_path.name}: {doc.page_count} pages\n"]

    for page in doc:
        text = page.get_text()
        lines.append(f"--- Page {page.number + 1} ({len(text)} chars) ---")

        if len(text.strip()) < 50:
            lines.append("WARNING: almost no text - probably a scanned page, needs OCR")
        if "\ufffd" in text:
            lines.append("WARNING: replacement characters found - font encoding problem")

        lines.append(text)

        for i, table in enumerate(page.find_tables().tables):
            lines.append(f"=== Table {i + 1} on page {page.number + 1} ===")
            for row in table.extract():
                lines.append(str(row))

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    in_dir = Path("data/raw")
    out_dir = Path("data/extracted")
    out_dir.mkdir(parents=True, exist_ok=True)

    for pdf_path in sorted(in_dir.glob("*.pdf")):
        try:
            main(pdf_path, out_dir / f"{pdf_path.stem}.txt")
        except Exception as e:
            print(f"FAILED {pdf_path.name}: {e}")
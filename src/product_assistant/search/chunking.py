"""Split the product documents into chunks for vector search, in four ways, so they
can be compared on the same questions (evaluate/retrieval.py).

    fixed       fixed-size windows of characters per page, with overlap
    recursive   split on blank lines, then lines, then words, and pack the pieces up to a size
    structure   one chunk per table row (with its column headers) and per text paragraph
    records     one chunk per extracted product and per variant (data/extracted/*.json):
                the result of Stages 2-3, written out as text

Every chunk starts with a context header (document, page, product where known) because a
chunk is retrieved on its own: "230 (Q) 240 (F)" means nothing without its product.
"""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf

RAW = Path("data/raw")
EXTRACTED = Path("data/extracted")
MAX_CHARS = 800
OVERLAP = 100


@dataclass
class Chunk:
    strategy: str
    doc: str          # PDF file stem
    page: int | None
    text: str         # what is shown and searched for evidence
    context: str      # header put in front of the text when embedding
    meta: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.strategy}:{self.doc}:{self.page}:{self.meta.get('n', 0)}"

    def embed_text(self) -> str:
        return f"{self.context}\n{self.text}"

    def as_dict(self) -> dict:
        return {**asdict(self), "id": self.id}


def tidy(text: str) -> str:
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n\n", text)).strip()


def header(doc: str, page: int | None, extra: str = "") -> str:
    return f"[{doc}" + (f" | page {page}" if page else "") + (f" | {extra}" if extra else "") + "]"


# --- fixed --------------------------------------------------------------------------

def fixed_chunks(doc: str, pages: list[str], size: int = MAX_CHARS, overlap: int = OVERLAP) -> list[Chunk]:
    out = []
    for p, text in enumerate(pages, start=1):
        text = tidy(text)
        start = 0
        while start < len(text):
            piece = text[start:start + size]
            out.append(Chunk("fixed", doc, p, piece, header(doc, p), {"n": len(out)}))
            if start + size >= len(text):
                break
            start += size - overlap
    return out


# --- recursive ----------------------------------------------------------------------

SEPARATORS = ["\n\n", "\n", " "]


def split_recursive(text: str, size: int, separators: list[str] = SEPARATORS) -> list[str]:
    """Pieces no longer than size: split on the first separator that occurs, recurse on
    pieces that are still too long, then pack neighbours together up to size."""
    if len(text) <= size:
        return [text]
    sep = next((s for s in separators if s in text), None)
    if sep is None:
        return [text[i:i + size] for i in range(0, len(text), size)]
    rest = separators[separators.index(sep) + 1:]
    pieces = []
    for part in text.split(sep):
        pieces += split_recursive(part, size, rest) if len(part) > size else [part]
    packed, current = [], ""
    for piece in pieces:
        candidate = f"{current}{sep}{piece}" if current else piece
        if len(candidate) <= size:
            current = candidate
        else:
            if current.strip():
                packed.append(current)
            current = piece
    if current.strip():
        packed.append(current)
    return packed


def recursive_chunks(doc: str, pages: list[str], size: int = MAX_CHARS) -> list[Chunk]:
    out = []
    for p, text in enumerate(pages, start=1):
        for piece in split_recursive(tidy(text), size):
            out.append(Chunk("recursive", doc, p, piece.strip(), header(doc, p), {"n": len(out)}))
    return out


# --- structure ----------------------------------------------------------------------

def clean_cell(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def table_row_texts(grid: list[list[str | None]]) -> list[str]:
    """One text per row. Two columns: 'label: value'. More: 'header: value; ...', with
    merged cells (None) filled from the row above."""
    if not grid:
        return []
    if max(len(r) for r in grid) == 2:
        return [f"{clean_cell(r[0])}: {clean_cell(r[1])}".strip(": ") for r in grid if any(clean_cell(c) for c in r)]
    headers = [clean_cell(h) for h in grid[0]]
    out, above = [], [""] * len(headers)
    for row in grid[1:]:
        cells = [above[j] if c is None and j < len(above) else clean_cell(c) for j, c in enumerate(row)]
        above = cells + above[len(cells):]
        parts = [f"{h}: {c}" if h else c for h, c in zip(headers, cells) if c]
        if parts:
            out.append("; ".join(parts))
    return out


def structure_chunks(doc: str, pdf: Path, size: int = MAX_CHARS) -> list[Chunk]:
    out = []
    document = pymupdf.open(pdf)
    for p, page in enumerate(document, start=1):
        tables = page.find_tables().tables
        boxes = [pymupdf.Rect(t.bbox) for t in tables]
        for t_index, table in enumerate(tables, start=1):
            for row in table_row_texts(table.extract()):
                out.append(Chunk("structure", doc, p, row, header(doc, p, f"table {t_index}"),
                                 {"n": len(out), "kind": "table row"}))
        paragraph = ""
        for block in page.get_text("blocks"):
            if any(pymupdf.Rect(block[:4]).intersects(b) for b in boxes):
                continue
            text = clean_cell(block[4])
            if not text:
                continue
            if paragraph and len(paragraph) + len(text) + 1 > size:
                out.append(Chunk("structure", doc, p, paragraph, header(doc, p), {"n": len(out), "kind": "text"}))
                paragraph = ""
            paragraph = f"{paragraph}\n{text}" if paragraph else text
        if paragraph:
            out.append(Chunk("structure", doc, p, paragraph, header(doc, p), {"n": len(out), "kind": "text"}))
    return out


# --- records ------------------------------------------------------------------------

def show_value(m: dict) -> str:
    kind, unit = m["kind"], (" " + m["unit"]) if m.get("unit") else ""
    if kind == "text":
        return m.get("text") or ""
    if kind == "range":
        value = f"{m['min']:g}-{m['max']:g}{unit}"
    elif kind == "options":
        value = " / ".join(f"{o:g}" if isinstance(o, (int, float)) else str(o) for o in m["options"]) + unit
    else:
        prefix = {"min": "at least ", "max": "up to "}.get(kind, "")
        value = f"{prefix}{m['value']:g}{unit}"
    if m.get("condition"):
        value += f" [{m['condition']}]"
    if m.get("tolerance_plus") is not None:
        pct = " %" if m.get("tolerance_is_percent") else ""
        value += f" (+{m['tolerance_plus']:g}/-{m['tolerance_minus']:g}{pct})"
    return value


def measurement_lines(measurements: list[dict]) -> list[str]:
    return [f"{m['name'].replace('_', ' ')}: {show_value(m)}" for m in measurements]


def record_file(doc: str) -> Path | None:
    """The most complete extraction of a document: hybrid, then LLM, then rules."""
    for suffix in (".hybrid.products.json", ".llm.products.json", ".products.json"):
        path = EXTRACTED / f"{doc}{suffix}"
        if path.exists():
            return path
    return None


def records_chunks(doc: str, products: list[dict]) -> list[Chunk]:
    out = []
    for product in products:
        name = product["name"]
        title = f"{name} ({product.get('category') or 'product'}; manufacturer {product.get('manufacturer', 'unknown')})"
        lines = measurement_lines(product.get("attributes", []))
        out.append(Chunk("records", doc, None, "\n".join([title] + lines), header(doc, None, name),
                         {"n": len(out), "product": name}))
        for v in product.get("variants", []):
            options = ", ".join(f"{k} {val}" for k, val in v.get("options", {}).items())
            ident = f"{name}, item {v['item_number']}" if v.get("item_number") else f"{name}, {v['key']}"
            text = "\n".join([f"{ident}" + (f" ({options})" if options else "")]
                             + measurement_lines(v.get("measurements", [])))
            pages = sorted({m["source"]["page"] for m in v.get("measurements", [])
                            if m.get("source") and m["source"].get("page")})
            out.append(Chunk("records", doc, pages[0] if pages else None, text,
                             header(doc, pages[0] if pages else None, name), {"n": len(out), "product": name}))
    return out


# --- all ----------------------------------------------------------------------------

STRATEGIES = ("fixed", "recursive", "structure", "records")


def all_chunks(strategy: str, pdfs: list[Path] | None = None) -> list[Chunk]:
    from product_assistant.text import page_texts
    out = []
    for pdf in pdfs or sorted(RAW.glob("*.pdf")):
        doc = pdf.stem
        if strategy == "fixed":
            out += fixed_chunks(doc, page_texts(pdf))
        elif strategy == "recursive":
            out += recursive_chunks(doc, page_texts(pdf))
        elif strategy == "structure":
            out += structure_chunks(doc, pdf)
        elif strategy == "records":
            path = record_file(doc)
            if path is not None:
                out += records_chunks(doc, json.loads(path.read_text(encoding="utf-8")))
        else:
            raise ValueError(f"unknown strategy {strategy!r}")
    return out


if __name__ == "__main__":
    for s in STRATEGIES:
        chunks = all_chunks(s)
        sizes = [len(c.text) for c in chunks]
        print(f"{s:10} {len(chunks):5} chunks, {sum(sizes) / max(len(sizes), 1):6.0f} chars on average, "
              f"longest {max(sizes, default=0)}")

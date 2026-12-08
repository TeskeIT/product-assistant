"""Document text: read a PDF page by page, normalise text for comparison, and find a
quote in it. Used wherever a model's quote is checked against the document."""

import re
from pathlib import Path

import pymupdf


def page_texts(pdf_path: Path) -> list[str]:
    """Text of every page. A hyphen at a line end is KEPT, only the line break goes.

    From the text alone we cannot tell "manufac-\nture" (a word split for layout)
    from "non-\nsterile" (a real hyphen). Joining both turned "non-sterile" into
    "nonsterile", and the review then reported an inconsistency we had created.
    Keeping the hyphen changes nothing that was really there; "manufac-ture"
    looks odd, but models read it fine.
    """
    doc = pymupdf.open(pdf_path)
    return [re.sub(r"(\w)-\n(\w)", r"\1-\2", page.get_text()) for page in doc]


def normalise(text: str) -> str:
    """For quote checking: lower case, single spaces, unified dashes and quotes, and
    hyphens inside words ignored - so "non-sterile", "nonsterile" and "non-\nsterile"
    all match, whichever way the PDF or the model wrote it."""
    text = (text.lower().replace("‐", "-").replace("–", "-").replace("’", "'").replace("‘", "'")
            .replace("”", '"').replace("“", '"').replace("″", '"'))
    text = re.sub(r"[®™©]", "", text)
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)   # hyphen at a line end
    text = re.sub(r"(?<=[^\W\d_])-(?=[^\W\d_])", "", text)  # hyphen between letters
    return re.sub(r"\s+", " ", text).strip()


def quote_found(quote: str, pages: list[str], page: int | None) -> int | None:
    """Return the page the quote really is on, or None if it is nowhere in the document."""
    needle = normalise(quote)
    if not needle:
        return None
    candidates = [page] if page and 1 <= page <= len(pages) else []
    candidates += [i for i in range(1, len(pages) + 1) if i not in candidates]
    for p in candidates:
        if needle in normalise(pages[p - 1]):
            return p
    return None

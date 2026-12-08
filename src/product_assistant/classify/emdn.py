"""Classify a product into the European Medical Device Nomenclature (EMDN).

    uv run emdn build                                  # index the terminal codes in Qdrant
    uv run emdn classify "Karma Medical wheelchair specifications" "KM-2500"
    uv run emdn classify "SW EcoTek PF-95BK glove" "PF-95BK" --model claude-haiku-5-5

The EMDN (data/emdn/emdn.xlsx, downloaded from the European Commission) has ~8,500
codes in a tree of up to seven levels; ~6,800 are terminal, and a device must get the most
specific terminal code that fits. Three steps, the same shape as answer/rag.py:

  1. candidates  the model writes a short generic description of the product, and search
                 uses it (bge-m3 vectors and BM25, fused): the 15 best, plus the other codes
                 of their groups, become C1..C30. 13/13 on the key with both models; the
                 product text as query got 11/13 (--query text --no-expand). Each code is indexed with
                 its ancestors ('NITRILE EXAMINATION / TREATMENT GLOVES | GLOVES >
                 EXAMINATION / TREATMENT GLOVES > SYNTHETIC ...'), because a term alone
                 often says little ('OTHER').
  2. pick        the model decides whether the product is a medical device at all (with a
                 quote from the product text), then picks a candidate or 'none'.
  3. verify      in code: the quote must be in the product text, the label must name a
                 candidate, and every candidate is a terminal code by construction.
"""

import argparse
import json
import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from product_assistant.llm import DEFAULT_MODEL, Usage, ask, make_call
from product_assistant.text import normalise

EMDN_FILE = Path("data/emdn/emdn.xlsx")
CANDIDATES = 15
MAX_CANDIDATES = 30  # after expansion by branch
DEPTH = 30  # each search list going into the fusion


# --- the code list ------------------------------------------------------------------

def load_codes(path: Path = EMDN_FILE) -> list[dict]:
    """Every code with its term, level, terminal flag and the terms of its ancestors."""
    import openpyxl

    sheet = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    rows = list(sheet.iter_rows(values_only=True))
    header = next(i for i, r in enumerate(rows) if r and "CODE" in [str(c).strip().upper() for c in r if c])
    names = [str(c).strip().upper() if c else "" for c in rows[header]]
    col = {"code": names.index("CODE"), "level": names.index("LEVEL"),
           "term": next(i for i, n in enumerate(names) if n.startswith("TERM")),
           "terminal": next(i for i, n in enumerate(names) if n.startswith("TERMINAL"))}
    terms: dict[str, str] = {}
    codes = []
    for r in rows[header + 1:]:
        if not r or not r[col["code"]]:
            continue
        code, term = str(r[col["code"]]).strip(), str(r[col["term"]]).strip()
        terms[code] = term
        codes.append({"code": code, "term": term, "level": int(r[col["level"]]),
                      "terminal": str(r[col["terminal"]]).strip().upper() == "YES"})
    for c in codes:
        # ancestors are the codes that are prefixes of this one ('T0102' of 'T01020204')
        c["path"] = [terms[c["code"][:n]] for n in range(1, len(c["code"])) if c["code"][:n] in terms]
    return codes


def code_text(c: dict) -> str:
    return f"{c['term']} | " + " > ".join(c["path"])


# --- candidates -----------------------------------------------------------------------

def collection_name(embedder) -> str:
    from product_assistant.search.pipeline import collection

    return collection("emdn", embedder)


def build_index(client, embedder, codes: list[dict], rebuild: bool = False) -> int:
    """Terminal codes only: a device must get a terminal code, so nothing else can be picked."""
    from product_assistant.search import keywords
    from qdrant_client.models import (Distance, Modifier, PointStruct, SparseVector, SparseVectorParams,
                                      VectorParams)

    terminal = [c for c in codes if c["terminal"]]
    name = collection_name(embedder)
    if client.collection_exists(name) and not rebuild and client.count(name).count == len(terminal):
        return len(terminal)
    texts = [code_text(c) for c in terminal]
    vectors = embedder.embed(texts)
    sparse = keywords.doc_vectors(texts)
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(name, vectors_config={"dense": VectorParams(size=len(vectors[0]), distance=Distance.COSINE)},
                             sparse_vectors_config={"bm25": SparseVectorParams(modifier=Modifier.IDF)})
    points = [PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, "emdn:" + c["code"])),
                          vector={"dense": v, "bm25": SparseVector(indices=i, values=w)},
                          payload=c | {"id": c["code"], "text": code_text(c)})
              for c, v, (i, w) in zip(terminal, vectors, sparse)]
    for start in range(0, len(points), 256):
        client.upsert(name, points=points[start:start + 256])
    return len(terminal)


def expand_by_branch(cands: list[dict], codes: list[dict], top: int = 5,
                     limit: int = MAX_CANDIDATES) -> list[dict]:
    """Add every terminal code of the groups (first five characters, e.g. Y1221 wheelchairs)
    that the best candidates fall in. Search finds the right group easily but can miss the
    right sibling: for 'Ergo Lite' it found self-propelled, electric and accessory codes,
    but not PUSH WHEELCHAIRS. The siblings are few, so all of them can be shown."""
    seen = {c["code"] for c in cands}
    out = list(cands)
    for group in dict.fromkeys(c["code"][:5] for c in cands[:top] if len(c["code"]) > 5):
        for c in codes:
            if c["terminal"] and c["code"].startswith(group) and c["code"] not in seen and len(out) < limit:
                out.append(c | {"id": c["code"], "text": code_text(c), "expanded": True})
                seen.add(c["code"])
    return out


class Describe(BaseModel):
    description: str = Field(description="The kind of device in generic words, at most 15 words")


DESCRIBE_SYSTEM = """Describe the product below as a medical device nomenclature would name its type: generic words for what kind of device it is, its material or drive, and its use. No brand, model or numbers. At most 15 words. Example: "disposable nitrile examination gloves, powder-free" or "manual wheelchair pushed by an attendant"."""


def describe(text: str, call) -> str:
    """Query writing: the model turns the product text into the words the code list uses.
    The raw text of the Ansell sheet (standards, chemicals, sizes) led search to codes for
    laboratory equipment and surgical gloves."""
    answer, _, _ = ask(call, Describe, DESCRIBE_SYSTEM, text)
    return answer.description


def candidates(client, embedder, query: str, k: int = CANDIDATES) -> list[dict]:
    from product_assistant.search import keywords
    from qdrant_client.models import SparseVector

    from product_assistant.search.pipeline import fuse

    name = collection_name(embedder)
    dense = client.query_points(name, query=embedder.embed([query])[0], using="dense", limit=DEPTH, with_payload=True)
    indices, values = keywords.query_vector(query)
    lists = [[p.payload for p in dense.points]]
    if indices:
        sparse = client.query_points(name, query=SparseVector(indices=indices, values=values), using="bm25",
                                     limit=DEPTH, with_payload=True)
        lists.append([p.payload for p in sparse.points])
    return fuse(lists, k)


# --- the product -----------------------------------------------------------------------

def product_text(doc: str, product: str, max_chars: int = 2500) -> str:
    """What we know about the product: its records (the product line, then every distinct
    value line over all its variants), and for a single-product sheet the start of the
    document too, where the intended use and the regulatory claims usually are.

    All variants, not the first: KM-5000's first two variants have no wheel sizes (cells
    the PDF leaves empty), so a first-variant text said nothing about propulsion."""
    from product_assistant.search.chunking import RAW, measurement_lines, record_file, records_chunks

    path = record_file(doc)
    records = json.loads(path.read_text(encoding="utf-8")) if path else []
    match = [p for p in records if p["name"] == product]
    if not match:
        raise SystemExit(f"no product {product!r} in {path}; there are: {[p['name'] for p in records]}")
    lines = records_chunks(doc, match)[0].text.split("\n")
    for v in match[0].get("variants", []):
        lines += [line for line in measurement_lines(v.get("measurements", [])) if line not in lines]
    text = "\n".join(lines)[:max_chars]
    if len(records) == 1:
        from product_assistant.text import page_texts

        text += "\n\nFrom the document:\n" + page_texts(RAW / f"{doc}.pdf")[0][:max_chars]
    return text


# --- the pick ---------------------------------------------------------------------------

Label = Literal[tuple(f"C{i}" for i in range(1, MAX_CANDIDATES + 1)) + ("none",)]


class EmdnPick(BaseModel):
    medical: Literal["yes", "no", "unclear"] = Field(
        description="Is the product a medical device: for patients, healthcare or medical examination?")
    medical_quote: str = Field(description="Words copied exactly from the product text that show it")
    reason: str = Field(description="Why the chosen candidate fits best, or why none does")
    candidate: Label = Field(description="The most specific candidate that fits, or none")


SYSTEM = """You assign a European Medical Device Nomenclature (EMDN) code to a product, using only the product text and the candidate codes given.

1. Decide first whether the product is a medical device: intended for patients, healthcare or medical examination. Wheelchairs and gloves for medical examination are; gloves sold only for food handling or industry are not. Quote the words of the product text that show it, copied exactly.
2. If it is, pick the candidate that fits most specifically: material, type and use must all match. Pick none if no candidate fits.
3. Manual wheelchairs: rear self-propelled wheelchairs have large rear wheels (about 20-24 in) that the user turns with handrims; push wheelchairs have small rear wheels (about 12-16 in) and are pushed by an attendant."""


def build_prompt(text: str, cands: list[dict]) -> str:
    lines = [f"C{i}: {c['code']} {c['term']} ({' > '.join(c['path'])})" for i, c in enumerate(cands, start=1)]
    return f"Product text:\n{text}\n\nCandidate EMDN codes:\n" + "\n".join(lines)


def classify(text: str, cands: list[dict], call) -> dict:
    pick, attempts, seconds = ask(call, EmdnPick, SYSTEM, build_prompt(text, cands))
    quote_ok = bool(normalise(pick.medical_quote)) and normalise(pick.medical_quote) in normalise(text)
    chosen = None
    if pick.candidate != "none":
        index = int(pick.candidate[1:])
        chosen = cands[index - 1] if index <= len(cands) else None
    if pick.medical == "no":
        decision = "not a medical device"
    elif chosen is None:
        decision = "unsure"
    else:
        decision = chosen["code"]
    return {"decision": decision, "medical": pick.medical, "medical_quote": pick.medical_quote,
            "quote_ok": quote_ok, "reason": pick.reason, "candidate": pick.candidate,
            "term": chosen["term"] if chosen else None,
            "candidates": [c["code"] for c in cands], "attempts": attempts, "seconds": round(seconds, 2)}


class Classifier:
    """query: 'text' searches with the product text, 'llm' with a description the model
    writes first. expand: add the siblings of the best candidates' groups."""

    def __init__(self, model: str, usage: Usage | None = None, query: str = "llm", expand: bool = True):
        from qdrant_client import QdrantClient

        from product_assistant.search.pipeline import QDRANT_URL, OllamaEmbedder

        self.client, self.embedder = QdrantClient(url=QDRANT_URL), OllamaEmbedder(persist=False)
        self.call, self.query, self.expand = make_call(model, usage), query, expand
        if not self.client.collection_exists(collection_name(self.embedder)):
            raise SystemExit("no EMDN index yet: run 'uv run emdn build' first")
        self.codes = load_codes() if expand else []

    def __call__(self, doc: str, product: str) -> dict:
        text = product_text(doc, product)
        query = describe(text, self.call) if self.query == "llm" else text.split("\n\nFrom the document:")[0][:1200]
        cands = candidates(self.client, self.embedder, query)
        if self.expand:
            cands = expand_by_branch(cands, self.codes)
        return classify(text, cands, self.call) | {"doc": doc, "product": product, "query": query}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "classify"])
    parser.add_argument("doc", nargs="?")
    parser.add_argument("product", nargs="?")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--query", choices=["text", "llm"], default="llm",
                        help="search with a description the model writes (default), or the product text")
    parser.add_argument("--no-expand", dest="expand", action="store_false",
                        help="do not add the siblings of the best candidates' groups")
    args = parser.parse_args()
    if args.command == "build":
        from qdrant_client import QdrantClient

        from product_assistant.search.pipeline import QDRANT_URL, OllamaEmbedder

        codes = load_codes()
        n = build_index(QdrantClient(url=QDRANT_URL), OllamaEmbedder(persist=False), codes, args.rebuild)
        print(f"{len(codes)} codes read, {n} terminal codes indexed")
        return
    if not (args.doc and args.product):
        parser.error("classify needs a document and a product name")
    usage = Usage(args.model)
    r = Classifier(args.model, usage, args.query, args.expand)(args.doc, args.product)
    print(f"  searched with: {r['query'][:200]}")
    print(f"\n{r['decision']}  {r['term'] or ''}")
    print(f"  medical device: {r['medical']}  \"{r['medical_quote']}\"  ({'found' if r['quote_ok'] else 'QUOTE NOT FOUND'})")
    print(f"  {r['reason']}")
    print(f"  candidates: {', '.join(r['candidates'])}")
    print(f"  {usage}")


if __name__ == "__main__":
    main()

"""Metadata filter: when a question names a product, search only that product's document.

A filter runs inside the search (Qdrant's `query_filter`), so it removes other documents
before ranking instead of after. Its risk is silent: a wrong filter makes the right chunk
unreachable, and no re-ranker can bring it back. So the router only filters when it is
sure, and the eval counts how often it filtered and how often it filtered wrongly.

How the router decides, without an LLM:
    names     each document's name, the product names in its extracted records and its
              item numbers ('Flexx', 'KM-BT10', 'PF-95BK', '92134110', ...)
    tokens    split like keyword search does (keywords.tokens)
    unique    a name token counts only if it appears in the text of that document and of
              no other: 'karma' and 'flexx' qualify, 'nitrile', 'blue' and 'wheelchair' do
              not. That keeps a common word in a product name ('Disposable Blue Nitrile
              Gloves') from steering a question about another glove.
A question that contains a unique token of one or more documents is filtered to those
documents; otherwise it is searched unfiltered.
"""

import json
import re

import keywords


def useful(token: str) -> bool:
    """Long enough to be a name: a word of three letters or more, or a number or code of
    five characters or more ('92-134', '199/4'). Short numbers like '2' or '125' are too
    common to identify anything."""
    if token in keywords.STOPWORDS or len(token) < 3:
        return False
    return bool(re.search(r"[a-z]", token)) or len(token) >= 5


def names_from_records(products: list[dict]) -> list[str]:
    out = []
    for product in products:
        out.append(product["name"])
        for v in product.get("variants", []):
            if v.get("item_number"):
                out.append(str(v["item_number"]))
    return out


class Router:
    def __init__(self, names: dict[str, list[str]], texts: dict[str, str]):
        """names: document -> its names; texts: document -> its full text."""
        # everything a document says about itself: its text, its file name, its names
        said = {doc: set(keywords.tokens(texts.get(doc, ""))) | set(keywords.tokens(" ".join([doc, *names.get(doc, [])])))
                for doc in set(texts) | set(names)}
        self.unique: dict[str, set[str]] = {}
        for doc, doc_names in names.items():
            candidates = {t for name in [doc, *doc_names] for t in keywords.tokens(name) if useful(t)}
            others = set().union(*(tokens for d, tokens in said.items() if d != doc))
            self.unique[doc] = candidates - others

    def route(self, question: str) -> list[str] | None:
        """The documents the question names, or None for 'search everything'."""
        tokens = set(keywords.tokens(question))
        docs = [doc for doc, unique in self.unique.items() if tokens & unique]
        return docs or None

    def why(self, question: str) -> dict[str, list[str]]:
        tokens = set(keywords.tokens(question))
        return {doc: sorted(tokens & unique) for doc, unique in self.unique.items() if tokens & unique}


def build_router(texts: dict[str, str]) -> Router:
    """Names from the record files next to the documents (chunking.record_file)."""
    from chunking import record_file

    names = {}
    for doc in texts:
        path = record_file(doc)
        names[doc] = names_from_records(json.loads(path.read_text(encoding="utf-8"))) if path else []
    return Router(names, texts)

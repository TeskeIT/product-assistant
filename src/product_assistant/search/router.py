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

from product_assistant.search import keywords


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
    def __init__(self, names: dict[str, list[str]], texts: dict[str, str],
                 products: dict[str, list[str]] | None = None):
        """names: document -> its names; texts: document -> its full text;
        products: document -> the product names in its records (for products())."""
        self.product_names = products or {}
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

    def products(self, question: str) -> list[tuple[str, str]]:
        """Products the question names exactly, as whole words, longest name first wins:
        'the Flexx Tall' names Flexx Tall, not Flexx; 'the Flexx wheelchair' names Flexx."""
        text = " " + re.sub(r"[^a-z0-9]+", " ", question.lower()) + " "
        found = []
        for doc, names in self.product_names.items():
            for name in names:
                words = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
                if len(words) >= 3 and f" {words} " in text:
                    found.append((doc, name, words))
        longest = [f for f in found if not any(f[2] != g[2] and f" {f[2]} " in f" {g[2]} " for g in found)]
        return [(doc, name) for doc, name, _ in longest]

    def why(self, question: str) -> dict[str, list[str]]:
        tokens = set(keywords.tokens(question))
        return {doc: sorted(tokens & unique) for doc, unique in self.unique.items() if tokens & unique}


def build_router(texts: dict[str, str]) -> Router:
    """Names from the record files next to the documents (chunking.record_file)."""
    from product_assistant.search.chunking import record_file

    names, products = {}, {}
    for doc in texts:
        path = record_file(doc)
        records = json.loads(path.read_text(encoding="utf-8")) if path else []
        names[doc] = names_from_records(records)
        products[doc] = [p["name"] for p in records]
    return Router(names, texts, products)

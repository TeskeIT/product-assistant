"""Answer a question from the documents, with a verified quote behind every claim.

    uv run rag.py "What is the shelf life of Peha-soft nitrile fino gloves?"
    uv run rag.py "Is the PF-95BK latex-free?" --model claude-haiku-5-5

Three steps:
  1. retrieve  fixed and records chunks, hybrid search, the metadata filter, the
               re-ranker, diversity (one variant of a product at a time) and the
               product the question names first; the top 5 become sources S1..S5
  2. answer    the model gets the question and the numbered sources, and must return
               each fact as a claim: statement, source label and an exact quote; or
               found = false when the sources do not answer the question
  3. verify    in code, not by the model: every quote must appear in the source it cites.
               A claim whose quote is not there is marked, and so is the answer.

The model can still be wrong in ways step 3 cannot see (a real quote that does not
support the statement): rag_eval.py measures correctness against an answer key.
"""

import argparse
import time
from typing import Literal

from pydantic import BaseModel, Field

from llm_extract import DEFAULT_MODEL, Usage, ask, make_call, normalise

RETRIEVAL = "fixed:hybrid+records:hybrid/filter/rerank/diverse/product"  # 22/22 for gemma and Haiku
SOURCES = 5


SourceLabel = Literal["S1", "S2", "S3", "S4", "S5"]  # one per source (SOURCES): no "S1, S2", no "N/A"
Status = Literal["answered", "partly", "not_in_sources"]


class Claim(BaseModel):
    statement: str = Field(description="One fact the answer relies on, in your own words")
    source: SourceLabel = Field(description="The label of the one source that states it")
    quote: str = Field(description="Words copied exactly from that source that state the fact, at most about 20 words")


class RagAnswer(BaseModel):
    status: Status = Field(description="answered: the sources answer the whole question; partly: only part "
                                       "of it; not_in_sources: they do not answer it")
    claims: list[Claim] = Field(description="Every fact the answer uses; empty when status is not_in_sources")
    answer: str = Field(description="The answer in one to three sentences, or what the sources do not cover")


SYSTEM = """You answer questions about medical products using only the numbered sources given with the question.

Rules:
1. Use only facts the sources state. Do not use your own knowledge of the products, even when you are sure, and do not infer a property the sources do not state (for example "nitrile, so latex-free").
2. For every fact your answer uses, add a claim: the fact, the label of the one source that states it (S1, S2, ...), and a quote copied exactly, character for character, from that source. Keep each quote to the few words that state the fact. A fact found in two sources is two claims.
3. Set the status before you answer. answered: the sources answer the whole question. partly: they answer only part of it; answer that part and say what is missing. not_in_sources: they do not answer it; give no claims, and say what the sources do not cover.
4. Answer in one to three sentences. Name the product, and give values with their units as the source gives them."""


def source_text(hit: dict) -> str:
    return f"{hit['context']}\n{hit['text']}"


def build_prompt(question: str, hits: list[dict]) -> str:
    blocks = [f"[S{i}] {source_text(h)}" for i, h in enumerate(hits, start=1)]
    return f"Question: {question}\n\nSources:\n\n" + "\n\n".join(blocks)


def verify(answer: RagAnswer, hits: list[dict]) -> list[dict]:
    """Check each claim: does its source exist, and does its quote appear in that source?"""
    out = []
    for claim in answer.claims:
        label = claim.source.strip().strip("[]").upper()
        index = int(label[1:]) if label.startswith("S") and label[1:].isdigit() else 0
        if not 1 <= index <= len(hits):
            status = "unknown source"
        elif not normalise(claim.quote):
            status = "empty quote"
        elif normalise(claim.quote) in normalise(source_text(hits[index - 1])):
            status = "ok"
        else:
            status = "quote not in source"
        out.append(claim.model_dump() | {"status": status, "hit": index if status != "unknown source" else None})
    return out


class Retriever:
    """The Stage 5 pipeline behind one call."""

    def __init__(self, spec: str = RETRIEVAL):
        from qdrant_client import QdrantClient

        from chunking import all_chunks
        from reranker import CrossEncoderReranker
        from retrieval_eval import QDRANT_URL, OllamaEmbedder
        from router import build_router

        self.spec = spec
        self.client, self.embedder, self.reranker = QdrantClient(url=QDRANT_URL), OllamaEmbedder(), CrossEncoderReranker()
        texts: dict[str, list[str]] = {}
        for c in all_chunks("fixed"):
            texts.setdefault(c.doc, []).append(c.text)
        self.router = build_router({doc: "\n".join(parts) for doc, parts in texts.items()})

    def __call__(self, question: str, k: int = SOURCES) -> list[dict]:
        from retrieval_eval import retrieve

        return retrieve(self.client, self.embedder, self.spec, question, k, self.reranker, self.router)


def answer_question(question: str, retriever, call, k: int = SOURCES) -> dict:
    started = time.perf_counter()
    hits = retriever(question, k)
    retrieved = time.perf_counter()
    answer, attempts, _ = ask(call, RagAnswer, SYSTEM, build_prompt(question, hits))
    claims = verify(answer, hits)
    return {
        "question": question,
        "status": answer.status,
        "found": answer.status != "not_in_sources",
        "answer": answer.answer,
        "claims": claims,
        "all_quotes_ok": bool(claims) and all(c["status"] == "ok" for c in claims),
        "sources": [{"label": f"S{i}", "doc": h["doc"], "page": h.get("page"), "id": h["id"],
                     "context": h["context"], "text": h["text"]} for i, h in enumerate(hits, start=1)],
        "attempts": attempts,
        "seconds_retrieval": round(retrieved - started, 2),
        "seconds_answer": round(time.perf_counter() - retrieved, 2),
    }


def show(result: dict) -> None:
    print(f"\n{result['answer']}")
    if result["status"] != "answered":
        print(f"  ({'the sources answer only part of this' if result['status'] == 'partly' else 'the sources do not answer this'})")
    for c in result["claims"]:
        mark = "ok" if c["status"] == "ok" else c["status"].upper()
        src = result["sources"][c["hit"] - 1] if c["hit"] else None
        where = f"{src['doc']}, page {src['page']}" if src and src["page"] else (src["doc"] if src else "?")
        print(f"  [{c['source']}] {mark:5} \"{c['quote']}\"  ({where})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--show-sources", action="store_true", help="print the retrieved sources too")
    args = parser.parse_args()
    usage = Usage(args.model)
    result = answer_question(args.question, Retriever(), make_call(args.model, usage))
    if args.show_sources:
        for s in result["sources"]:
            print(f"\n[{s['label']}] {s['context']}\n{s['text'][:600]}")
    show(result)
    print(f"\n  {usage}; retrieval {result['seconds_retrieval']} s")


if __name__ == "__main__":
    main()

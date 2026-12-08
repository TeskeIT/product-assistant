"""Index the chunks of every strategy in Qdrant and measure retrieval on test questions.

    uv run retrieval-eval build            # chunk, embed (bge-m3 via Ollama), index in Qdrant
    uv run retrieval-eval eval             # ask the questions, score each strategy
    uv run retrieval-eval eval --strategies fixed records fixed+records structure+records
    uv run retrieval-eval eval --questions answer_keys/retrieval_questions_hard.json
    uv run retrieval-eval eval --strategies structure structure:bm25 structure:hybrid
                                              # '+' fuses collections with Reciprocal Rank Fusion
    uv run retrieval-eval run --fake       # both, with a word-count embedder and Qdrant in
                                              # memory: tests the plumbing without Ollama or Docker

Scores per strategy (answer_keys/retrieval_questions.json):
    answerable   some chunk of the strategy contains the evidence: the best retrieval could do.
                 A chunker that cuts the evidence apart, or leaves out the product name, loses
                 the question before any search happens.
    hit@1, recall@5   a chunk with the evidence is ranked first / among the first five
    MRR          mean of 1/rank of the first hit (0 if not in the top five)
    pool@20      a chunk with the evidence is among the first 20: what a re-ranker could reach
Search methods, written after a colon (default dense):
    dense        bge-m3 vectors: finds meaning, also when the question uses other words
    bm25         keyword search on sparse vectors (search/keywords.py): finds exact words and codes
    hybrid       both, merged with Reciprocal Rank Fusion
Every collection holds both vectors of a chunk, so methods need no separate index.
'/rerank' after a spec re-ranks the top POOL candidates with a cross-encoder (search/reranker.py);
'/filter' searches only the documents a question names (search/router.py); '/diverse' keeps
near-duplicate chunks from crowding the top (Maximal Marginal Relevance):
    uv run retrieval-eval eval --strategies fixed:hybrid/rerank fixed:hybrid/filter/rerank/diverse
Embeddings are cached in data/embeddings/, so a rebuild only embeds new or changed chunks.
"""

import argparse
import json
import re
import time
from pathlib import Path

from product_assistant.search.chunking import STRATEGIES, all_chunks
from product_assistant.search.reranker import CrossEncoderReranker, WordOverlapReranker
from product_assistant.search.router import build_router
from product_assistant.search.pipeline import (K, METHODS, POOL, QDRANT_URL, STEPS, OllamaEmbedder,
                                               WordCountEmbedder, build, check_index, chunks_of, collection,
                                               parse_part, retrieve, steps_of)

QUESTIONS = Path("answer_keys/retrieval_questions.json")


# --- evidence ----------------------------------------------------------------------

def squash(text: str) -> str:
    text = text.lower().replace("–", "-").replace("—", "-").replace("‐", "-")
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s*-\s*", "-", text)


def first_full_rank(ranked: list[dict], question: dict) -> int | None:
    """The rank at which the evidence is complete: for a question with one right document,
    the first chunk with the evidence; with several ('Which gloves have a shelf life of
    three years?'), the rank by which every right document has shown its evidence.
    Counting any one of them, as before, let a search that lost the Hartmann chunk score
    as perfect."""
    docs = question["doc"] if isinstance(question["doc"], list) else [question["doc"]]
    seen: set[str] = set()
    for i, chunk in enumerate(ranked, start=1):
        if has_evidence(chunk, question):
            seen.add(chunk["doc"])
            if seen >= set(docs):
                return i
    return None


def has_evidence(chunk: dict, question: dict) -> bool:
    docs = question["doc"] if isinstance(question["doc"], list) else [question["doc"]]
    if chunk["doc"] not in docs:  # a question can have several right documents
        return False
    text = squash(f"{chunk['context']}\n{chunk['text']}")
    return all(any(squash(alt) in text for alt in group) for group in question["evidence"])


# --- embedders ----------------------------------------------------------------------


# --- index and search ---------------------------------------------------------------


def evaluate(client, embedder, strategies=STRATEGIES, k: int = K, questions_file: Path = QUESTIONS,
             reranker=None, router=None) -> dict:
    questions = json.loads(questions_file.read_text(encoding="utf-8"))["questions"]
    results = {}
    for name in {collection(parse_part(p)[0], embedder)
                 for s in strategies for p in s.split("/")[0].split("+")}:
        check_index(client, name)
    for strategy in strategies:
        chunks = chunks_of(strategy)
        started = time.perf_counter()
        rows = []
        for q in questions:
            answerable = any(has_evidence(c, q) for c in chunks)
            ranked = retrieve(client, embedder, strategy, q["question"], POOL, reranker, router)
            rank = first_full_rank(ranked, q)
            rows.append({"id": q["id"], "answerable": answerable, "rank": rank})
        n = len(rows)
        results[strategy] = {
            "answerable": sum(r["answerable"] for r in rows) / n,
            "hit@1": sum(r["rank"] == 1 for r in rows) / n,
            f"recall@{k}": sum(r["rank"] is not None and r["rank"] <= k for r in rows) / n,
            f"pool@{POOL}": sum(r["rank"] is not None for r in rows) / n,
            "mrr": sum(1 / r["rank"] for r in rows if r["rank"] and r["rank"] <= k) / n,
            "seconds": (time.perf_counter() - started) / n,
            "rows": rows,
        }
    width = max(10, *(len(s) for s in results))
    print(f"\n{'strategy':{width}} {'chunks':>6} {'answerable':>10} {'hit@1':>6} {'recall@' + str(k):>9} "
          f"{'MRR':>5} {'pool@' + str(POOL):>8} {'s/question':>10}")
    for strategy, r in results.items():
        print(f"{strategy:{width}} {len(chunks_of(strategy)):>6} {r['answerable']:>10.0%} {r['hit@1']:>6.0%} "
              f"{r[f'recall@{k}']:>9.0%} {r['mrr']:>5.2f} {r[f'pool@{POOL}']:>8.0%} {r['seconds']:>10.2f}")
    kinds = list(dict.fromkeys(q.get("kind") for q in questions if q.get("kind")))
    if kinds:
        print(f"\nrecall@{k} by kind of question")
        print(f"{'kind':{width}} " + " ".join(f"{s:>{max(9, len(s))}}" for s in results))
        for kind in kinds:
            idx = [i for i, q in enumerate(questions) if q.get("kind") == kind]
            cells = [f"{sum((results[s]['rows'][i]['rank'] or 99) <= k for i in idx)}/{len(idx)}" for s in results]
            print(f"{kind:{width}} " + " ".join(f"{c:>{max(9, len(s))}}" for c, s in zip(cells, results)))
    print(f"\nper question: rank of the first chunk with the evidence ('-' = not in the top {POOL}, "
          f"'x' = no chunk has it; a rank above {k} counts for pool@{POOL} only)")
    print(f"{'id':4} " + " ".join(f"{s:>{max(9, len(s))}}" for s in results))
    for i, q in enumerate(questions):
        cells = []
        for s in results:
            row = results[s]["rows"][i]
            cells.append(f"{'x' if not row['answerable'] else (row['rank'] or '-')!s:>{max(9, len(s))}}")
        print(f"{q['id']:4} " + " ".join(cells) + f"   {q['question'][:60]}")
    if router is not None and any("filter" in steps_of(s) for s in strategies):
        report_routes(router, questions)
    return results


def report_routes(router, questions: list[dict]) -> None:
    """Which questions the filter narrowed, to what, and whether that kept the right document."""
    filtered = wrong = 0
    print("\nmetadata filter: documents each question was narrowed to (unfiltered questions left out)")
    for q in questions:
        docs = router.route(q["question"])
        if not docs:
            continue
        right = q["doc"] if isinstance(q["doc"], list) else [q["doc"]]
        ok = any(d in docs for d in right)
        filtered += 1
        wrong += not ok
        why = "; ".join(f"{d[:22]} ({', '.join(t)})" for d, t in router.why(q["question"]).items())
        print(f"{q['id']:4} {'ok   ' if ok else 'WRONG'} {why}")
    print(f"filtered {filtered}/{len(questions)} questions, {wrong} wrongly")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "eval", "run"])
    parser.add_argument("--fake", action="store_true", help="word-count embedder and Qdrant in memory")
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--fresh-rerank", action="store_true",
                        help="re-score every pair instead of using data/rerank/ (to time the re-ranker)")
    parser.add_argument("--questions", type=Path, default=QUESTIONS,
                        help="question file, e.g. answer_keys/retrieval_questions_hard.json")
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGIES),
                        help=f"any of {', '.join(STRATEGIES)}, optionally with :{'/:'.join(METHODS)}; "
                             f"join with '+' to fuse, e.g. fixed+records or structure:hybrid+records")
    args = parser.parse_args()
    for s in args.strategies:
        if any(step not in STEPS for step in steps_of(s)):
            parser.error(f"unknown step in {s!r}: only {', '.join('/' + st for st in STEPS)}")
        for part in s.split("/")[0].split("+"):
            strategy, method = parse_part(part)
            if strategy not in STRATEGIES or method not in METHODS:
                parser.error(f"unknown strategy or method {part!r}")
    from qdrant_client import QdrantClient

    client = QdrantClient(":memory:") if args.fake else QdrantClient(url=QDRANT_URL)
    embedder = WordCountEmbedder() if args.fake else OllamaEmbedder()
    if args.fake and args.command == "eval":
        parser.error("--fake keeps the index in memory: use 'run' to build and evaluate in one go")
    if args.command in ("build", "run"):
        build(client, embedder, sorted({parse_part(p)[0] for s in args.strategies
                                        for p in s.split("/")[0].split("+")}))
    if args.command in ("eval", "run"):
        reranker = None
        if any("rerank" in steps_of(s) for s in args.strategies):
            reranker = WordOverlapReranker() if args.fake else CrossEncoderReranker(fresh=args.fresh_rerank)
        router = None
        if any({"filter", "product"} & set(steps_of(s)) for s in args.strategies):
            texts: dict[str, list[str]] = {}
            for c in all_chunks("fixed"):
                texts.setdefault(c.doc, []).append(c.text)
            router = build_router({doc: "\n".join(parts) for doc, parts in texts.items()})
        evaluate(client, embedder, args.strategies, args.k, args.questions, reranker, router)


if __name__ == "__main__":
    main()

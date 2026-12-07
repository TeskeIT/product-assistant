"""Index the chunks of every strategy in Qdrant and measure retrieval on test questions.

    uv run retrieval_eval.py build            # chunk, embed (bge-m3 via Ollama), index in Qdrant
    uv run retrieval_eval.py eval             # ask the questions, score each strategy
    uv run retrieval_eval.py eval --strategies fixed records fixed+records structure+records
    uv run retrieval_eval.py eval --questions answer_keys/retrieval_questions_hard.json
    uv run retrieval_eval.py eval --strategies structure structure:bm25 structure:hybrid
                                              # '+' fuses collections with Reciprocal Rank Fusion
    uv run retrieval_eval.py run --fake       # both, with a word-count embedder and Qdrant in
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
    bm25         keyword search on sparse vectors (keywords.py): finds exact words and codes
    hybrid       both, merged with Reciprocal Rank Fusion
Every collection holds both vectors of a chunk, so methods need no separate index.
'/rerank' after a spec re-ranks the top POOL candidates with a cross-encoder (reranker.py);
'/filter' searches only the documents a question names (router.py); '/diverse' keeps
near-duplicate chunks from crowding the top (Maximal Marginal Relevance):
    uv run retrieval_eval.py eval --strategies fixed:hybrid/rerank fixed:hybrid/filter/rerank/diverse
Embeddings are cached in data/embeddings/, so a rebuild only embeds new or changed chunks.
"""

import argparse
import hashlib
import json
import math
import re
import time
import urllib.request
import uuid
from pathlib import Path

import keywords
from chunking import STRATEGIES, Chunk, all_chunks
from reranker import CrossEncoderReranker, WordOverlapReranker, rerank
from router import build_router

QUESTIONS = Path("answer_keys/retrieval_questions.json")
CACHE = Path("data/embeddings")
OLLAMA_EMBED = "http://localhost:11434/api/embed"
QDRANT_URL = "http://localhost:6333"
MODEL = "bge-m3"
K = 5
METHODS = ("dense", "bm25", "hybrid")
FUSE_DEPTH = 20  # each list going into a fusion is this long, so a chunk ranked 6th still counts
POOL = 20        # candidates handed to the re-ranker; pool@20 is the re-ranker's ceiling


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

class OllamaEmbedder:
    """bge-m3 through Ollama, with a cache on disk keyed by model and text."""

    def __init__(self, model: str = MODEL, batch: int = 32, persist: bool = True):
        """persist=False keeps the cache in memory only: for large one-off sets (the 6,800
        EMDN codes would add ~140 MB to the JSON file; Qdrant keeps their vectors anyway)."""
        self.model, self.batch, self.persist = model, batch, persist
        CACHE.mkdir(parents=True, exist_ok=True)
        self.path = CACHE / (re.sub(r"[^\w.-]+", "-", model) + ".json")
        self.cache = (json.loads(self.path.read_text(encoding="utf-8"))
                      if persist and self.path.exists() else {})

    def key(self, text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def embed(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if self.key(t) not in self.cache]
        for i in range(0, len(missing), self.batch):
            part = missing[i:i + self.batch]
            body = json.dumps({"model": self.model, "input": part}).encode("utf-8")
            request = urllib.request.Request(OLLAMA_EMBED, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=600) as response:
                vectors = json.loads(response.read())["embeddings"]
            for text, vector in zip(part, vectors):
                self.cache[self.key(text)] = vector
            if len(missing) > 1:
                print(f"  embedded {min(i + self.batch, len(missing))}/{len(missing)}", end="\r")
        if missing and self.persist:
            self.path.write_text(json.dumps(self.cache), encoding="utf-8")
        if missing and len(missing) > 1:
            print()
        return [self.cache[self.key(t)] for t in texts]


class WordCountEmbedder:
    """For tests only: words hashed into a fixed-size vector. Finds shared words, not
    meaning, so its scores say nothing about bge-m3; it exercises the plumbing."""
    model = "word-count"

    def __init__(self, dims: int = 512):
        self.dims = dims

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            v = [0.0] * self.dims
            for word in re.findall(r"[a-z0-9]+(?:[.,/-][a-z0-9]+)*", text.lower()):
                v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dims] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out


# --- index and search ---------------------------------------------------------------

def collection(strategy: str, embedder) -> str:
    return f"{strategy}_{re.sub(r'[^a-z0-9]+', '_', embedder.model.lower())}"


def build(client, embedder, strategies=STRATEGIES) -> dict[str, int]:
    """One collection per strategy, each point with two named vectors: 'dense' (the
    embedding) and 'bm25' (sparse word weights; Qdrant supplies the IDF)."""
    from qdrant_client.models import (Distance, Modifier, PointStruct, SparseVector, SparseVectorParams,
                                      VectorParams)

    counts = {}
    for strategy in strategies:
        chunks = all_chunks(strategy)
        started = time.perf_counter()
        texts = [c.embed_text() for c in chunks]
        vectors = embedder.embed(texts)
        sparse = keywords.doc_vectors(texts)
        name = collection(strategy, embedder)
        if client.collection_exists(name):
            client.delete_collection(name)
        client.create_collection(
            name,
            vectors_config={"dense": VectorParams(size=len(vectors[0]), distance=Distance.COSINE)},
            sparse_vectors_config={"bm25": SparseVectorParams(modifier=Modifier.IDF)})
        points = [PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.id)),
                              vector={"dense": v, "bm25": SparseVector(indices=idx, values=val)},
                              payload=c.as_dict())
                  for c, v, (idx, val) in zip(chunks, vectors, sparse)]
        for i in range(0, len(points), 256):
            client.upsert(name, points=points[i:i + 256])
        counts[strategy] = len(chunks)
        print(f"{strategy:10} {len(chunks):5} chunks indexed in {name} ({time.perf_counter() - started:.1f} s)")
    return counts


def parse_part(part: str) -> tuple[str, str]:
    """'structure:bm25' -> ('structure', 'bm25'); no method means dense."""
    strategy, _, method = part.partition(":")
    return strategy, method or "dense"


def check_index(client, name: str) -> None:
    info = client.get_collection(name)
    if not info.config.params.sparse_vectors or "bm25" not in info.config.params.sparse_vectors:
        raise SystemExit(f"{name} was built before keyword search was added: run 'build' again "
                         f"(embeddings are cached, so it is quick)")


def search(client, embedder, strategy: str, question: str, k: int = K, method: str = "dense",
           docs: list[str] | None = None, product: str | None = None) -> list[dict]:
    """docs: search only these documents; product: only this product's records chunks
    (metadata filters, applied inside Qdrant)."""
    from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue, SparseVector

    name = collection(strategy, embedder)
    if method == "hybrid":
        return fuse([search(client, embedder, strategy, question, FUSE_DEPTH, m, docs, product)
                     for m in ("dense", "bm25")], k)
    must = []
    if docs:
        must.append(FieldCondition(key="doc", match=MatchAny(any=docs)))
    if product:
        must.append(FieldCondition(key="meta.product", match=MatchValue(value=product)))
    only = Filter(must=must) if must else None
    if method == "bm25":
        indices, values = keywords.query_vector(question)
        if not indices:
            return []
        query, using = SparseVector(indices=indices, values=values), "bm25"
    else:
        query, using = embedder.embed([question])[0], "dense"
    result = client.query_points(name, query=query, using=using, query_filter=only, limit=k, with_payload=True)
    return [p.payload | {"score": p.score} for p in result.points]


RRF_K = 60  # the usual constant: a rank-1 hit in one list is worth 1/61


def fuse(lists: list[list[dict]], k: int = K) -> list[dict]:
    """Reciprocal Rank Fusion: each chunk scores the sum of 1/(RRF_K + rank) over the
    lists it appears in. Scores of different searches (cosine, BM25) cannot be compared
    directly; ranks can."""
    fused: dict[str, dict] = {}
    for hits in lists:
        for rank, hit in enumerate(hits, start=1):
            entry = fused.setdefault(hit["id"], hit | {"rrf": 0.0})
            entry["rrf"] += 1 / (RRF_K + rank)
    return sorted(fused.values(), key=lambda h: h["rrf"], reverse=True)[:k]


def search_fused(client, embedder, parts: list[str], question: str, k: int = K,
                 docs: list[str] | None = None) -> list[dict]:
    """Search each part ('fixed', 'records:bm25', ...) FUSE_DEPTH deep and fuse the lists."""
    lists = []
    for part in parts:
        strategy, method = parse_part(part)
        lists.append(search(client, embedder, strategy, question, FUSE_DEPTH, method, docs))
    return fuse(lists, k)


def chunks_of(spec: str) -> list[dict]:
    """The chunks of a strategy, or of every part of a fused one ('fixed+records')."""
    return [c.as_dict() for part in spec.split("/")[0].split("+") for c in all_chunks(parse_part(part)[0])]


STEPS = ("filter", "rerank", "diverse", "product")
MMR_LAMBDA = 0.7  # 1 = relevance only. With the 0/1 similarity of diversify, another product
                  # beats a second variant of a chosen one if its relevance is above
                  # (2 * 0.7 - 1) / 0.7 = 0.57; at 0.5 anything at all would, junk included


def diversify(hits: list[dict], k: int, lam: float = MMR_LAMBDA) -> list[dict]:
    """Maximal Marginal Relevance: pick, one at a time, the hit that is most relevant and
    least like the hits already picked:  lam * relevance - (1 - lam) * max similarity.
    Relevance is the re-ranker's score as a probability (or the rank, without one).
    Similarity is 1 for two chunks of the same product (records) or the same page (text),
    else 0: so a second variant of one product only comes in ahead of another product
    when it is clearly more relevant.

    Why: Karma has a records chunk per variant, and variants of one model are nearly the
    same text. Without this, near-copies of 'Flexx Tall' fill the top five.
    The first version used word overlap as similarity. It failed: records chunks of
    different products share their field names ('material', 'shelf life years'), so the
    Hartmann record looked like a copy of the RS Pro one and was dropped from a question
    about both (g19)."""
    if not hits:
        return []
    if all("rerank" in h for h in hits):
        # the re-ranker's score is a logit: the sigmoid turns it into 0..1, so every clearly
        # relevant chunk is near 1 and the near-duplicate penalty decides among them
        relevance = [1 / (1 + math.exp(-h["rerank"])) for h in hits]
    else:
        relevance = [1 - i / len(hits) for i in range(len(hits))]
    keys = [same_as(h) for h in hits]

    def similarity(i: int, j: int) -> float:
        return 1.0 if keys[i] == keys[j] else 0.0

    chosen: list[int] = []
    left = list(range(len(hits)))
    while left and len(chosen) < k:
        best = max(left, key=lambda i: lam * relevance[i]
                   - (1 - lam) * max((similarity(i, j) for j in chosen), default=0.0))
        chosen.append(best)
        left.remove(best)
    return [hits[i] for i in chosen]


def same_as(hit: dict) -> tuple:
    product = (hit.get("meta") or {}).get("product")
    return (hit.get("doc"), "product", product) if product else (hit.get("doc"), "page", hit.get("page"), hit.get("id") if hit.get("page") is None else None)


def named_products_first(client, embedder, spec: str, question: str, hits: list[dict], router) -> list[dict]:
    """Entity linking, the simple way: if the question names a product exactly ('the
    Flexx', not 'Flexx Tall'), fetch that product's best records chunk and put it first.
    A catalogue has families (Flexx, Flexx Tall, Flexx HD); search and re-ranker see the
    whole family as relevant, and the plain model the question names can drop out."""
    records = [p for p in spec.split("/")[0].split("+") if parse_part(p)[0] == "records"]
    if not records or router is None:
        return hits
    strategy, method = parse_part(records[0])
    first = []
    for doc, product in router.products(question):
        found = search(client, embedder, strategy, question, 1, method, [doc], product=product)
        first += [h | {"named": product} for h in found]
    ids = {h["id"] for h in first}
    return first + [h for h in hits if h["id"] not in ids]


def steps_of(spec: str) -> list[str]:
    """'fixed:hybrid/filter/rerank' -> ['filter', 'rerank']."""
    return spec.split("/")[1:]


def retrieve(client, embedder, spec: str, question: str, depth: int, reranker=None, router=None) -> list[dict]:
    """Run one spec: 'fixed', 'structure:bm25', 'fixed:hybrid+records', then optional steps:
    '/filter' searches only the documents the question names (router.py), '/rerank'
    re-ranks a pool of POOL candidates and keeps depth, '/diverse' reorders the pool so
    near-duplicates do not crowd the top (diversify), '/product' puts the records chunk
    of a product the question names exactly first (named_products_first)."""
    steps = steps_of(spec)
    parts = spec.split("/")[0].split("+")
    docs = router.route(question) if "filter" in steps and router is not None else None
    want = POOL if {"rerank", "diverse", "product"} & set(steps) else depth
    if len(parts) > 1:
        hits = search_fused(client, embedder, parts, question, want, docs)
    else:
        strategy, method = parse_part(parts[0])
        hits = search(client, embedder, strategy, question, want, method, docs)
    if "rerank" in steps:
        hits = rerank(reranker, question, hits, POOL if "diverse" in steps else depth)
    if "diverse" in steps:
        hits = diversify(hits, POOL if "product" in steps else depth)
    if "product" in steps:
        hits = named_products_first(client, embedder, spec, question, hits, router)[:depth]
    return hits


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

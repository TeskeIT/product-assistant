"""The search pipeline: index the chunks in Qdrant (dense and BM25 vectors), and retrieve
for a question with a spec such as 'fixed:hybrid+records:hybrid/filter/rerank/diverse/product'
(see evaluate/retrieval.py for the spec and the measurements)."""

import hashlib
import json
import math
import re
import time
import urllib.request
import uuid
from pathlib import Path

from product_assistant.search import keywords
from product_assistant.search.chunking import STRATEGIES, all_chunks
from product_assistant.search.reranker import rerank


CACHE = Path("data/embeddings")
OLLAMA_EMBED = "http://localhost:11434/api/embed"
QDRANT_URL = "http://localhost:6333"
MODEL = "bge-m3"
K = 5
METHODS = ("dense", "bm25", "hybrid")
FUSE_DEPTH = 20  # each list going into a fusion is this long, so a chunk ranked 6th still counts
POOL = 20        # candidates handed to the re-ranker; pool@20 is the re-ranker's ceiling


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
    '/filter' searches only the documents the question names (search/router.py), '/rerank'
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

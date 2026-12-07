"""Index the chunks of every strategy in Qdrant and measure retrieval on test questions.

    uv run retrieval_eval.py build            # chunk, embed (bge-m3 via Ollama), index in Qdrant
    uv run retrieval_eval.py eval             # ask the questions, score each strategy
    uv run retrieval_eval.py eval --strategies fixed records fixed+records structure+records
                                              # '+' fuses collections with Reciprocal Rank Fusion
    uv run retrieval_eval.py run --fake       # both, with a word-count embedder and Qdrant in
                                              # memory: tests the plumbing without Ollama or Docker

Scores per strategy (answer_keys/retrieval_questions.json):
    answerable   some chunk of the strategy contains the evidence: the best retrieval could do.
                 A chunker that cuts the evidence apart, or leaves out the product name, loses
                 the question before any search happens.
    hit@1, recall@5   a chunk with the evidence is ranked first / among the first five
    MRR          mean of 1/rank of the first hit (0 if not in the top five)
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

from chunking import STRATEGIES, Chunk, all_chunks

QUESTIONS = Path("answer_keys/retrieval_questions.json")
CACHE = Path("data/embeddings")
OLLAMA_EMBED = "http://localhost:11434/api/embed"
QDRANT_URL = "http://localhost:6333"
MODEL = "bge-m3"
K = 5


# --- evidence ----------------------------------------------------------------------

def squash(text: str) -> str:
    text = text.lower().replace("–", "-").replace("—", "-").replace("‐", "-")
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s*-\s*", "-", text)


def has_evidence(chunk: dict, question: dict) -> bool:
    if chunk["doc"] != question["doc"]:
        return False
    text = squash(f"{chunk['context']}\n{chunk['text']}")
    return all(any(squash(alt) in text for alt in group) for group in question["evidence"])


# --- embedders ----------------------------------------------------------------------

class OllamaEmbedder:
    """bge-m3 through Ollama, with a cache on disk keyed by model and text."""

    def __init__(self, model: str = MODEL, batch: int = 32):
        self.model, self.batch = model, batch
        CACHE.mkdir(parents=True, exist_ok=True)
        self.path = CACHE / f"{re.sub(r'[^\\w.-]+', '-', model)}.json"
        self.cache = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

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
        if missing:
            self.path.write_text(json.dumps(self.cache), encoding="utf-8")
            if len(missing) > 1:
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
    from qdrant_client.models import Distance, PointStruct, VectorParams

    counts = {}
    for strategy in strategies:
        chunks = all_chunks(strategy)
        started = time.perf_counter()
        vectors = embedder.embed([c.embed_text() for c in chunks])
        name = collection(strategy, embedder)
        if client.collection_exists(name):
            client.delete_collection(name)
        client.create_collection(name, vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE))
        points = [PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.id)), vector=v, payload=c.as_dict())
                  for c, v in zip(chunks, vectors)]
        for i in range(0, len(points), 256):
            client.upsert(name, points=points[i:i + 256])
        counts[strategy] = len(chunks)
        print(f"{strategy:10} {len(chunks):5} chunks indexed in {name} ({time.perf_counter() - started:.1f} s)")
    return counts


def search(client, embedder, strategy: str, question: str, k: int = K) -> list[dict]:
    vector = embedder.embed([question])[0]
    result = client.query_points(collection(strategy, embedder), query=vector, limit=k, with_payload=True)
    return [p.payload | {"score": p.score} for p in result.points]


RRF_K = 60  # the usual constant: a rank-1 hit in one list is worth 1/61


def search_fused(client, embedder, strategies: list[str], question: str, k: int = K) -> list[dict]:
    """Search several collections and merge the lists with Reciprocal Rank Fusion: each
    chunk scores the sum of 1/(RRF_K + rank) over the lists it appears in. Scores of
    different collections cannot be compared directly; ranks can."""
    fused: dict[str, dict] = {}
    for strategy in strategies:
        for rank, hit in enumerate(search(client, embedder, strategy, question, k), start=1):
            entry = fused.setdefault(hit["id"], hit | {"rrf": 0.0})
            entry["rrf"] += 1 / (RRF_K + rank)
    return sorted(fused.values(), key=lambda h: h["rrf"], reverse=True)[:k]


def chunks_of(strategy: str) -> list[dict]:
    """The chunks of a strategy, or of every part of a fused one ('fixed+records')."""
    return [c.as_dict() for part in strategy.split("+") for c in all_chunks(part)]


def evaluate(client, embedder, strategies=STRATEGIES, k: int = K, show_misses: bool = True) -> dict:
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]
    results = {}
    for strategy in strategies:
        chunks = chunks_of(strategy)
        parts = strategy.split("+")
        rows = []
        for q in questions:
            answerable = any(has_evidence(c, q) for c in chunks)
            ranked = (search_fused(client, embedder, parts, q["question"], k) if len(parts) > 1
                      else search(client, embedder, strategy, q["question"], k))
            rank = next((i for i, c in enumerate(ranked, start=1) if has_evidence(c, q)), None)
            rows.append({"id": q["id"], "answerable": answerable, "rank": rank,
                         "top": f"{ranked[0]['doc'][:24]} p{ranked[0]['page']}" if ranked else "-"})
        n = len(rows)
        results[strategy] = {
            "answerable": sum(r["answerable"] for r in rows) / n,
            "hit@1": sum(r["rank"] == 1 for r in rows) / n,
            f"recall@{k}": sum(r["rank"] is not None for r in rows) / n,
            "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
            "rows": rows,
        }
    width = max(10, *(len(s) for s in results))
    print(f"\n{'strategy':{width}} {'chunks':>6} {'answerable':>10} {'hit@1':>6} {'recall@' + str(k):>9} {'MRR':>5}")
    for strategy, r in results.items():
        print(f"{strategy:{width}} {len(chunks_of(strategy)):>6} {r['answerable']:>10.0%} {r['hit@1']:>6.0%} "
              f"{r[f'recall@{k}']:>9.0%} {r['mrr']:>5.2f}")
    print(f"\nper question: rank of the first chunk with the evidence ('-' = not in the top {k}, "
          f"'x' = no chunk has it)")
    print(f"{'id':4} " + " ".join(f"{s:>{max(9, len(s))}}" for s in results))
    for i, q in enumerate(questions):
        cells = []
        for s in results:
            row = results[s]["rows"][i]
            cells.append(f"{'x' if not row['answerable'] else (row['rank'] or '-')!s:>{max(9, len(s))}}")
        print(f"{q['id']:4} " + " ".join(cells) + f"   {q['question'][:60]}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "eval", "run"])
    parser.add_argument("--fake", action="store_true", help="word-count embedder and Qdrant in memory")
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGIES),
                        help=f"any of {', '.join(STRATEGIES)}; join with '+' to fuse, e.g. fixed+records")
    args = parser.parse_args()
    for s in args.strategies:
        if any(part not in STRATEGIES for part in s.split("+")):
            parser.error(f"unknown strategy {s!r}")
    from qdrant_client import QdrantClient

    client = QdrantClient(":memory:") if args.fake else QdrantClient(url=QDRANT_URL)
    embedder = WordCountEmbedder() if args.fake else OllamaEmbedder()
    if args.fake and args.command == "eval":
        parser.error("--fake keeps the index in memory: use 'run' to build and evaluate in one go")
    if args.command in ("build", "run"):
        build(client, embedder, sorted({part for s in args.strategies for part in s.split("+")}))
    if args.command in ("eval", "run"):
        evaluate(client, embedder, args.strategies, args.k)


if __name__ == "__main__":
    main()

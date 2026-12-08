"""Re-ranking: a second, slower model that reads the question and each candidate chunk
together and scores how well the chunk answers it.

Search (dense, BM25 or hybrid) compares a question vector with chunk vectors that were
computed separately: fast enough for every chunk, but neither side sees the other. A
cross-encoder takes the pair as one input, so every word of the question can attend to
every word of the chunk. That is far more accurate and far too slow for a whole
collection, so the usual design is two steps:

    search    -> a pool of ~20 candidates   (recall: is the right chunk in the pool?)
    re-rank   -> reorder the pool, keep 5   (precision: is it near the top?)

A re-ranker can only reorder what the search found: "pool@20" in evaluate/retrieval.py is
its ceiling.

The model is BAAI/bge-reranker-v2-m3 (same family as bge-m3, multilingual, ~570M
parameters), run with transformers. The first run downloads it (~2.3 GB) from Hugging
Face. It runs on the GPU if torch sees one, else on the CPU (slower, still fine for
these question sets). Scores are cached in data/rerank/, so a second eval is instant.
"""

import hashlib
import json
import re
from pathlib import Path

CACHE = Path("data/rerank")
MODEL = "BAAI/bge-reranker-v2-m3"


class CrossEncoderReranker:
    def __init__(self, model: str = MODEL, batch: int = 8, max_length: int = 512, fresh: bool = False):
        """fresh=True scores every pair again (still saving them): for timing a new setup."""
        self.model_name, self.batch, self.max_length, self.fresh = model, batch, max_length, fresh
        self.model = self.tokenizer = None
        CACHE.mkdir(parents=True, exist_ok=True)
        self.path = CACHE / (re.sub(r"[^\w.-]+", "-", model) + ".json")
        self.cache = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def key(self, question: str, text: str) -> str:
        return hashlib.sha1(f"{question}\0{text}".encode("utf-8")).hexdigest()

    def load(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        where = torch.cuda.get_device_name(0) if self.device == "cuda" else "cpu"
        print(f"  loading {self.model_name} on {where} (torch {torch.__version__})")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        if self.device == "cuda":
            model = model.half()  # half precision: about twice as fast on the GPU, same ranking
        self.model = model.to(self.device).eval()

    def score(self, question: str, texts: list[str]) -> list[float]:
        missing = [t for t in dict.fromkeys(texts) if self.fresh or self.key(question, t) not in self.cache]
        if missing:
            import torch

            if self.model is None:
                self.load()
            for i in range(0, len(missing), self.batch):
                part = missing[i:i + self.batch]
                inputs = self.tokenizer([[question, t] for t in part], padding=True, truncation=True,
                                        max_length=self.max_length, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    logits = self.model(**inputs).logits.view(-1).float().tolist()
                for text, value in zip(part, logits):
                    self.cache[self.key(question, text)] = value
            self.path.write_text(json.dumps(self.cache), encoding="utf-8")
        return [self.cache[self.key(question, t)] for t in texts]


class WordOverlapReranker:
    """For tests only: counts question words found in the chunk. Exercises the plumbing."""
    model_name = "word-overlap"

    def score(self, question: str, texts: list[str]) -> list[float]:
        words = set(re.findall(r"[a-z0-9]+", question.lower()))
        return [float(len(words & set(re.findall(r"[a-z0-9]+", t.lower())))) for t in texts]


def rerank(reranker, question: str, hits: list[dict], k: int) -> list[dict]:
    """Reorder the candidate hits by the re-ranker's score and keep the best k."""
    scores = reranker.score(question, [f"{h['context']}\n{h['text']}" for h in hits])
    ranked = sorted(zip(hits, scores), key=lambda pair: pair[1], reverse=True)
    return [h | {"rerank": s} for h, s in ranked[:k]]

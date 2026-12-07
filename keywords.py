"""Keyword search: turn text into BM25-weighted sparse vectors for Qdrant.

A dense vector (bge-m3) carries meaning; a sparse vector carries the exact words. Each
word becomes one dimension (a hash of the word) with a weight; most dimensions are zero,
so only the non-zero ones are stored. Qdrant multiplies each weight by the word's IDF
(rare words count more), computed over the collection (Modifier.IDF), and sums the
matches: that is BM25.

    score(doc, query) = sum over query words w in doc of  idf(w) * tf_part(w, doc)
    tf_part = tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / avg_len))

tf_part is what this module computes. It grows with how often a word occurs, but levels
off (k1), and it is lowered for long chunks (b), so a long chunk does not win just by
containing every word once.

The tokenizer matters more than the formula on these documents: product codes like
455-A265-S092-X31, 942 199/4 and EN12184 have to match however the question writes them.
"""

import re
import zlib
from collections import Counter

K1 = 1.2
B = 0.75

STOPWORDS = set("""
a an and are as at be by can do does for from has have how i in is it its of on or
the to use used what when where which who with each much many my me there this that
""".split())

TOKEN = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")
PART = re.compile(r"[a-z]+|[0-9]+")


def stem(word: str) -> str:
    """Very light: plural to singular, so 'gloves' meets 'glove' and 'viruses' 'virus'."""
    if not word.isalpha() or len(word) <= 3:
        return word
    if re.search(r"(ses|xes|ches|shes)$", word):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokens(text: str) -> list[str]:
    """Words, lowercased and stemmed, without stopwords. A code keeps its whole form and
    also adds its letter and number parts: '455-A265-S092-X31' gives the whole code plus
    455, 265, 092 and 31 (single letters are dropped, numbers kept), so a question with
    'EN 12184' still meets a sheet with 'EN12184'."""
    out = []
    for tok in TOKEN.findall(text.lower().replace("–", "-").replace("—", "-")):
        if tok in STOPWORDS:
            continue
        out.append(stem(tok))
        parts = PART.findall(tok)
        if len(parts) > 1:
            out += [p for p in parts if (len(p) > 1 or p.isdigit()) and p not in STOPWORDS]
    return out


def index_of(token: str) -> int:
    """The token's dimension. crc32 is stable between runs (Python's hash() is not)."""
    return zlib.crc32(token.encode("utf-8"))


def doc_vectors(texts: list[str], k1: float = K1, b: float = B) -> list[tuple[list[int], list[float]]]:
    """One (indices, values) pair per text, weighted with BM25's term-frequency part."""
    counted = [Counter(tokens(t)) for t in texts]
    lengths = [sum(c.values()) for c in counted]
    avg = (sum(lengths) / len(lengths)) if lengths else 1.0
    out = []
    for counts, length in zip(counted, lengths):
        norm = k1 * (1 - b + b * length / (avg or 1.0))
        weights: dict[int, float] = {}
        for token, tf in counts.items():
            i = index_of(token)
            weights[i] = weights.get(i, 0.0) + tf * (k1 + 1) / (tf + norm)
        out.append((list(weights), list(weights.values())))
    return out


def query_vector(text: str) -> tuple[list[int], list[float]]:
    """Each distinct query word counts once; Qdrant adds the IDF."""
    indices = list(dict.fromkeys(index_of(t) for t in tokens(text)))
    return indices, [1.0] * len(indices)

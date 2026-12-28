"""Retrievers. BM25 runs anywhere with no setup; the Bedrock one uses Titan embeddings."""
from __future__ import annotations

import math
import re
from collections import Counter

from .chunk import Chunk

STOP = set("a an the of to in and or is are be for on at by with as that this it its your you do does how what when why who which can i my if from than not no".split())


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.docs = [tokens(c.section + " " + c.text) for c in chunks]
        self.avg = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in self.docs]

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = tokens(query)
        scores = []
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i])
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            scores.append(s)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.chunks[i], scores[i]) for i in order]


class EmbeddingRetriever:
    """Cosine similarity over embeddings from any function text -> list[float] (e.g. Bedrock Titan)."""

    def __init__(self, chunks: list[Chunk], embed):
        self.chunks, self.embed = chunks, embed
        self.vecs = [self._norm(embed(c.section + "\n" + c.text)) for c in chunks]

    @staticmethod
    def _norm(v):
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def search(self, query: str, k: int = 3):
        q = self._norm(self.embed(query))
        sims = [sum(a * b for a, b in zip(q, v)) for v in self.vecs]
        order = sorted(range(len(sims)), key=lambda i: -sims[i])[:k]
        return [(self.chunks[i], sims[i]) for i in order]

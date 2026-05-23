from __future__ import annotations

import math
from collections import Counter, defaultdict

from .documents import Chunk
from .text import tokenize


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._doc_tokens: dict[str, list[str]] = {}
        self._term_freqs: dict[str, Counter[str]] = {}
        self._doc_freqs: Counter[str] = Counter()
        self._avgdl = 0.0
        self._fit()

    def _fit(self) -> None:
        lengths: list[int] = []
        for chunk in self.chunks:
            tokens = tokenize(chunk.text)
            self._doc_tokens[chunk.chunk_id] = tokens
            counts = Counter(tokens)
            self._term_freqs[chunk.chunk_id] = counts
            for token in counts:
                self._doc_freqs[token] += 1
            lengths.append(len(tokens))
        self._avgdl = sum(lengths) / len(lengths) if lengths else 0.0

    def score(self, query: str) -> dict[str, float]:
        query_tokens = tokenize(query)
        if not query_tokens or not self.chunks or self._avgdl == 0.0:
            return {}

        scores: dict[str, float] = defaultdict(float)
        total_docs = len(self.chunks)
        for token in query_tokens:
            df = self._doc_freqs.get(token, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
            for chunk in self.chunks:
                counts = self._term_freqs[chunk.chunk_id]
                tf = counts.get(token, 0)
                if tf == 0:
                    continue
                dl = len(self._doc_tokens[chunk.chunk_id])
                denominator = tf + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                scores[chunk.chunk_id] += idf * (tf * (self.k1 + 1.0)) / denominator
        return dict(scores)

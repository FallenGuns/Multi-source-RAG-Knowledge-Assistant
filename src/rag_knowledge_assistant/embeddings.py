from __future__ import annotations

import hashlib
import math

from .text import tokenize


class HashingEmbedder:
    """Deterministic local dense embedder.

    This is a dependency-free stand-in for production embedding models. It maps
    tokens into a fixed-size dense vector using signed hashing and L2
    normalization. The interface can be replaced by OpenAI, BGE, E5, Voyage,
    or any other embedding backend.
    """

    def __init__(self, dim: int = 128) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in tokenize(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            weight = 1.0 + min(len(token), 12) / 12.0
            vector[index] += sign * weight
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

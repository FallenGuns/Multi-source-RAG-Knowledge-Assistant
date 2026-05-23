from __future__ import annotations

from .documents import Chunk
from .text import jaccard, tokenize


class HeuristicReranker:
    """Lightweight reranker with a cross-encoder-like interface."""

    def score(self, query: str, chunk: Chunk) -> float:
        query_tokens = tokenize(query)
        chunk_tokens = tokenize(chunk.text)
        if not query_tokens or not chunk_tokens:
            return 0.0
        coverage = len(set(query_tokens) & set(chunk_tokens)) / len(set(query_tokens))
        semantic_overlap = jaccard(query_tokens, chunk_tokens)
        phrase_bonus = 0.0
        lowered = chunk.text.lower()
        for token in set(query_tokens):
            if len(token) >= 4 and token in lowered:
                phrase_bonus += 0.015
        source_bonus = 0.03 if chunk.source_type in {"html", "web_html", "pdf", "docx"} else 0.0
        return min(1.0, 0.62 * coverage + 0.28 * semantic_overlap + phrase_bonus + source_bonus)

    def rerank(self, query: str, candidates: list[tuple[Chunk, float]], top_k: int) -> list[tuple[Chunk, float]]:
        rescored = []
        for chunk, base_score in candidates:
            rerank_score = self.score(query, chunk)
            fused = 0.65 * base_score + 0.35 * rerank_score
            rescored.append((chunk, fused))
        rescored.sort(key=lambda item: item[1], reverse=True)
        return rescored[:top_k]

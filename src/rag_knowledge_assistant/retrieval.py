from __future__ import annotations

from .bm25 import BM25Index
from .documents import Chunk, Evidence
from .embeddings import HashingEmbedder
from .query import QueryRewriter
from .reranker import HeuristicReranker
from .store import KnowledgeIndex
from .text import compact_snippet, cosine, minmax


class HybridRetriever:
    def __init__(self, index: KnowledgeIndex, bm25_weight: float = 0.48, dense_weight: float = 0.34, rerank_weight: float = 0.18) -> None:
        weight_sum = bm25_weight + dense_weight + rerank_weight
        if weight_sum <= 0:
            raise ValueError("at least one retrieval weight must be positive")
        self.index = index
        self.bm25_weight = bm25_weight / weight_sum
        self.dense_weight = dense_weight / weight_sum
        self.rerank_weight = rerank_weight / weight_sum
        self._chunk_by_id: dict[str, Chunk] = {chunk.chunk_id: chunk for chunk in index.chunks}
        self._bm25 = BM25Index(index.chunks)
        dim = int(index.metadata.get("embedding_dim", 128))
        self._embedder = HashingEmbedder(dim=dim)
        self._rewriter = QueryRewriter()
        self._reranker = HeuristicReranker()

    def _dense_scores(self, query: str) -> dict[str, float]:
        query_vector = self._embedder.embed(query)
        return {
            chunk_id: max(0.0, cosine(query_vector, embedding))
            for chunk_id, embedding in self.index.embeddings.items()
        }

    def retrieve(self, question: str, top_k: int = 5, candidate_k: int = 20) -> tuple[list[Evidence], dict[str, object]]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        bundle = self._rewriter.rewrite(question)

        bm25_scores: dict[str, float] = {}
        dense_scores: dict[str, float] = {}
        for subquery in bundle.subqueries:
            for chunk_id, score in self._bm25.score(subquery).items():
                bm25_scores[chunk_id] = max(bm25_scores.get(chunk_id, 0.0), score)
            for chunk_id, score in self._dense_scores(subquery).items():
                dense_scores[chunk_id] = max(dense_scores.get(chunk_id, 0.0), score)

        bm25_norm = minmax(bm25_scores)
        dense_norm = minmax(dense_scores)
        all_ids = set(bm25_norm) | set(dense_norm)
        fused: list[tuple[Chunk, float]] = []
        for chunk_id in all_ids:
            chunk = self._chunk_by_id.get(chunk_id)
            if chunk is None:
                continue
            base_score = self.bm25_weight * bm25_norm.get(chunk_id, 0.0) + self.dense_weight * dense_norm.get(chunk_id, 0.0)
            if base_score > 0.0:
                fused.append((chunk, base_score))
        fused.sort(key=lambda item: item[1], reverse=True)
        candidates = fused[:candidate_k]
        reranked = self._reranker.rerank(bundle.rewritten, candidates, top_k=top_k)

        evidences: list[Evidence] = []
        for idx, (chunk, score) in enumerate(reranked, start=1):
            evidences.append(
                Evidence(
                    citation_id=f"S{idx}",
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    source_uri=chunk.source_uri,
                    source_type=chunk.source_type,
                    score=round(float(score), 6),
                    text=compact_snippet(chunk.text, max_chars=520),
                    metadata=chunk.metadata,
                )
            )
        debug = {
            "query_original": bundle.original,
            "query_rewritten": bundle.rewritten,
            "subqueries": bundle.subqueries,
            "candidate_count": len(candidates),
            "retrieval_weights": {
                "bm25": self.bm25_weight,
                "dense": self.dense_weight,
                "rerank": self.rerank_weight,
            },
        }
        return evidences, debug

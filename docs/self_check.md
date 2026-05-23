# Self-check Report

## Completed checks

- Unit tests cover ingestion, chunking, index roundtrip, query rewriting, hybrid retrieval, citation answer generation, RAGAS-style metrics, and CLI smoke tests.
- The project runs without external model APIs or API keys.
- The sample corpus includes HTML, Markdown, DOCX, and PDF sources.
- The CLI supports three core flows: `ingest`, `ask`, and `eval`.
- Retrieval includes BM25, dense hashing embeddings, score fusion, and reranking.
- Answer generation returns citations and answer-level quality metrics.

## Known boundaries

- The default dense embedder is a deterministic local hashing embedder, not a production semantic embedding model.
- The default reranker is a heuristic local reranker, not a neural cross-encoder.
- PDF parsing uses `pypdf` when installed and a fallback extractor for simple text streams.
- RAGAS-style metrics are implemented as transparent approximations so the project can run offline.

## Production hardening roadmap

1. Replace `HashingEmbedder` with BGE/E5/OpenAI/Voyage embeddings.
2. Replace JSON index storage with FAISS, Qdrant, Milvus, LanceDB, or pgvector.
3. Replace `HeuristicReranker` with a cross-encoder reranker.
4. Add async web crawling, robots.txt handling, deduplication, and freshness checks.
5. Add GitHub Actions matrix tests and larger benchmark datasets.

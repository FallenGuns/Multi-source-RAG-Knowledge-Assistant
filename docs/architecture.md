# Architecture Notes

## Goal

The system demonstrates an AI Agent workflow for question answering over heterogeneous knowledge sources. The core design target is explainability: every answer should be traceable to citations, and each response should produce measurable quality signals.

## Agent components

1. **Document Loader Agent**
   - Parses PDFs, HTML pages, Word documents, Markdown, text files, and web URLs.
   - Normalizes source metadata into a common document schema.

2. **Index Builder Agent**
   - Splits normalized documents into overlapping chunks.
   - Builds BM25 statistics.
   - Generates deterministic dense vectors.

3. **Query Rewrite Agent**
   - Expands abbreviations and rewrites underspecified questions into retrieval-friendly forms.
   - Produces multiple subqueries for recall.

4. **Hybrid Retrieval Agent**
   - Combines BM25 and dense vector similarity.
   - Normalizes scores before fusion.

5. **Reranker Agent**
   - Reorders candidate chunks using query coverage, phrase match, and metadata features.

6. **Citation Answer Agent**
   - Synthesizes an extractive answer from retrieved evidence.
   - Returns source-level citations.

7. **Evaluation Agent**
   - Computes faithfulness, answer relevancy, citation coverage, context precision, and context recall proxy.

## Production extension points

- Replace `HashingEmbedder` with OpenAI, Voyage, BGE, E5, or Instructor embeddings.
- Replace JSON storage with FAISS, Qdrant, Milvus, LanceDB, or pgvector.
- Replace `HeuristicReranker` with a cross-encoder reranker.
- Replace extractive answer generation with a provider-backed LLM while preserving citation constraints.

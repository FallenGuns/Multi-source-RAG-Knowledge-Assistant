# Advisor Operating Guide

The assistant must answer from retrieved evidence and should not invent scholarship, visa, or admission policies.

For international student advising, every answer should cite the retrieved policy or advising document. If retrieved evidence is incomplete, the answer should say that the information is not available in the current knowledge base.

Recommended RAG workflow: rewrite the query, retrieve from BM25 and dense embeddings, rerank candidate chunks, generate a concise answer, attach citations, and evaluate faithfulness, answer relevancy, citation coverage, context precision, and context recall.

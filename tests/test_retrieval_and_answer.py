from __future__ import annotations

import unittest
from pathlib import Path

from rag_knowledge_assistant.answer import CitationAnswerGenerator
from rag_knowledge_assistant.loaders import load_sources
from rag_knowledge_assistant.query import QueryRewriter
from rag_knowledge_assistant.retrieval import HybridRetriever
from rag_knowledge_assistant.store import build_index

ROOT = Path(__file__).resolve().parents[1]


class RetrievalAndAnswerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        docs = load_sources([ROOT / "examples" / "docs"])
        cls.index = build_index(docs, chunk_size=60, overlap=15)

    def test_query_rewriter_expands_f1(self) -> None:
        bundle = QueryRewriter().rewrite("F1 visa docs")
        self.assertIn("I-20", bundle.rewritten)
        self.assertGreaterEqual(len(bundle.subqueries), 2)

    def test_hybrid_retrieval_returns_relevant_citation(self) -> None:
        retriever = HybridRetriever(self.index)
        evidences, debug = retriever.retrieve("What documents are required for an F-1 visa interview?", top_k=3)
        self.assertGreaterEqual(len(evidences), 1)
        self.assertEqual(evidences[0].citation_id, "S1")
        self.assertTrue(any("visa_requirements.html" in evidence.source_uri for evidence in evidences))
        self.assertIn("query_rewritten", debug)

    def test_answer_has_citations_and_evaluation(self) -> None:
        retriever = HybridRetriever(self.index)
        evidences, debug = retriever.retrieve("Can international applicants receive scholarships?", top_k=3)
        answer = CitationAnswerGenerator().generate("Can international applicants receive scholarships?", evidences, debug)
        self.assertIn("[S", answer.answer)
        self.assertGreater(answer.evaluation["citation_coverage"], 0.0)
        self.assertIn("faithfulness", answer.evaluation)
        self.assertGreaterEqual(len(answer.citations), 1)


if __name__ == "__main__":
    unittest.main()

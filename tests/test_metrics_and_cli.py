from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rag_knowledge_assistant.cli import main
from rag_knowledge_assistant.loaders import load_sources, read_jsonl
from rag_knowledge_assistant.metrics import evaluate_questions
from rag_knowledge_assistant.store import build_index

ROOT = Path(__file__).resolve().parents[1]


class MetricsAndCliTests(unittest.TestCase):
    def test_ragas_style_metrics_include_expected_keys(self) -> None:
        docs = load_sources([ROOT / "examples" / "docs"])
        index = build_index(docs, chunk_size=60, overlap=15)
        questions = read_jsonl(ROOT / "examples" / "eval_questions.jsonl")
        metrics = evaluate_questions(index, questions, top_k=3)
        aggregate = metrics["aggregate"]
        for key in [
            "context_precision",
            "context_recall_proxy",
            "answer_correctness_proxy",
            "faithfulness",
            "citation_coverage",
            "answer_relevancy",
        ]:
            self.assertIn(key, aggregate)
        self.assertEqual(len(metrics["rows"]), 3)

    def test_cli_ingest_ask_eval_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            index_path = temp / "index.json"
            metrics_path = temp / "metrics.json"
            rc = main([
                "ingest",
                "--input",
                str(ROOT / "examples" / "docs"),
                "--index",
                str(index_path),
                "--chunk-size",
                "60",
                "--overlap",
                "15",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(index_path.exists())

            rc = main([
                "ask",
                "--index",
                str(index_path),
                "--question",
                "What workflow should the assistant use for RAG answers?",
                "--json",
            ])
            self.assertEqual(rc, 0)

            rc = main([
                "eval",
                "--index",
                str(index_path),
                "--questions",
                str(ROOT / "examples" / "eval_questions.jsonl"),
                "--out",
                str(metrics_path),
            ])
            self.assertEqual(rc, 0)
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], "ragas_style_eval.v1")


if __name__ == "__main__":
    unittest.main()

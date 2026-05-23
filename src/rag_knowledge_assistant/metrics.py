from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Iterable

from .answer import CitationAnswerGenerator
from .retrieval import HybridRetriever
from .store import KnowledgeIndex
from .text import jaccard, tokenize


def _source_matches(source_uri: str, expected: str) -> bool:
    return expected.lower() in source_uri.lower() or source_uri.lower() in expected.lower()


def evaluate_questions(index: KnowledgeIndex, questions: Iterable[dict[str, object]], top_k: int = 5) -> dict[str, object]:
    retriever = HybridRetriever(index)
    generator = CitationAnswerGenerator()
    rows: list[dict[str, object]] = []

    for item in questions:
        question = str(item.get("question", "")).strip()
        if not question:
            continue
        reference = str(item.get("reference_answer", ""))
        expected_sources = [str(value) for value in item.get("expected_sources", [])] if isinstance(item.get("expected_sources", []), list) else []

        evidences, debug = retriever.retrieve(question, top_k=top_k)
        answer = generator.generate(question, evidences, debug)
        retrieved_sources = [evidence.source_uri for evidence in evidences]

        if expected_sources:
            covered = sum(1 for expected in expected_sources if any(_source_matches(src, expected) for src in retrieved_sources))
            context_recall = covered / len(expected_sources)
            precise = sum(1 for src in retrieved_sources if any(_source_matches(src, expected) for expected in expected_sources))
            context_precision = precise / len(retrieved_sources) if retrieved_sources else 0.0
        else:
            context_recall = 0.0
            context_precision = 0.0

        answer_correctness_proxy = jaccard(tokenize(reference), tokenize(answer.answer)) if reference else 0.0
        row = {
            "question": question,
            "answer": answer.answer,
            "context_precision": round(context_precision, 4),
            "context_recall_proxy": round(context_recall, 4),
            "answer_correctness_proxy": round(answer_correctness_proxy, 4),
            **answer.evaluation,
            "citations": answer.citations,
        }
        rows.append(row)

    metric_names = [
        "context_precision",
        "context_recall_proxy",
        "answer_correctness_proxy",
        "faithfulness",
        "groundedness",
        "citation_coverage",
        "answer_relevancy",
        "unsupported_claim_rate",
    ]
    aggregate = {
        name: round(mean(float(row[name]) for row in rows), 4) if rows else 0.0
        for name in metric_names
    }
    return {
        "schema_version": "ragas_style_eval.v1",
        "aggregate": aggregate,
        "rows": rows,
    }


def save_metrics(metrics: dict[str, object], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

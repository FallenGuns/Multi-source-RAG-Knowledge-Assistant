from __future__ import annotations

import re
from dataclasses import dataclass

from .documents import Evidence
from .evaluation import AnswerEvaluator
from .text import split_sentences, tokenize


@dataclass(frozen=True)
class RAGAnswer:
    question: str
    answer: str
    citations: list[dict[str, object]]
    evaluation: dict[str, float]
    debug: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": self.citations,
            "evaluation": self.evaluation,
            "debug": self.debug,
        }


class CitationAnswerGenerator:
    def __init__(self) -> None:
        self._evaluator = AnswerEvaluator()

    def _select_sentences(self, question: str, evidences: list[Evidence], max_sentences: int = 4) -> list[str]:
        query_terms = set(tokenize(question))
        selected: list[str] = []
        for evidence in evidences:
            sentence_scores: list[tuple[float, str]] = []
            for sentence in split_sentences(evidence.text):
                terms = set(tokenize(sentence))
                overlap = len(query_terms & terms)
                score = overlap / max(len(query_terms), 1)
                if score > 0:
                    sentence_scores.append((score, sentence))
            sentence_scores.sort(key=lambda item: item[0], reverse=True)
            if sentence_scores:
                sentence = sentence_scores[0][1]
            else:
                sentence = evidence.text
            sentence = re.sub(r"\s+", " ", sentence).strip()
            if sentence:
                selected.append(f"- {sentence} [{evidence.citation_id}]")
            if len(selected) >= max_sentences:
                break
        return selected

    def _evidence_for_answer(self, evidences: list[Evidence]) -> list[Evidence]:
        if not evidences:
            return []
        best_score = max(evidence.score for evidence in evidences)
        threshold = max(0.12, best_score * 0.35)
        filtered = [evidence for evidence in evidences if evidence.score >= threshold]
        return filtered[:4] or evidences[:1]

    def generate(self, question: str, evidences: list[Evidence], debug: dict[str, object] | None = None) -> RAGAnswer:
        if not evidences:
            answer = "I do not have enough retrieved evidence to answer this question."
            citations: list[dict[str, object]] = []
            evaluation = self._evaluator.evaluate(question, answer, evidences)
            return RAGAnswer(question=question, answer=answer, citations=citations, evaluation=evaluation, debug=debug or {})

        answer_evidences = self._evidence_for_answer(evidences)
        lines = self._select_sentences(question, answer_evidences)
        answer = "\n".join(lines)
        citations = [
            {
                "citation_id": evidence.citation_id,
                "title": evidence.title,
                "source_uri": evidence.source_uri,
                "source_type": evidence.source_type,
                "chunk_id": evidence.chunk_id,
                "score": evidence.score,
            }
            for evidence in answer_evidences
        ]
        evaluation = self._evaluator.evaluate(question, answer, answer_evidences)
        return RAGAnswer(question=question, answer=answer, citations=citations, evaluation=evaluation, debug=debug or {})

from __future__ import annotations

import re

from .documents import Evidence
from .text import jaccard, tokenize


class AnswerEvaluator:
    def evaluate(self, question: str, answer: str, evidences: list[Evidence]) -> dict[str, float]:
        answer_tokens = tokenize(answer)
        evidence_tokens = tokenize(" ".join(evidence.text for evidence in evidences))
        question_tokens = tokenize(question)

        answer_set = set(answer_tokens)
        evidence_set = set(evidence_tokens)
        unsupported_tokens = answer_set - evidence_set - set(question_tokens) - {"s1", "s2", "s3", "s4", "s5"}
        if answer_set:
            groundedness = len(answer_set & evidence_set) / len(answer_set)
            unsupported_claim_rate = len(unsupported_tokens) / len(answer_set)
        else:
            groundedness = 0.0
            unsupported_claim_rate = 1.0

        cited_ids = set(re.findall(r"\[(S\d+)\]", answer))
        evidence_ids = {evidence.citation_id for evidence in evidences}
        answer_lines = [line for line in answer.splitlines() if line.strip()]
        cited_lines = [line for line in answer_lines if re.search(r"\[(S\d+)\]", line)]
        citation_coverage = len(cited_lines) / len(answer_lines) if answer_lines else 0.0
        citation_validity = len(cited_ids & evidence_ids) / len(cited_ids) if cited_ids else 0.0
        answer_relevancy = jaccard(question_tokens, answer_tokens)
        faithfulness = max(0.0, min(1.0, groundedness * 0.72 + citation_coverage * 0.16 + citation_validity * 0.12))

        return {
            "faithfulness": round(faithfulness, 4),
            "groundedness": round(groundedness, 4),
            "citation_coverage": round(citation_coverage, 4),
            "answer_relevancy": round(answer_relevancy, 4),
            "unsupported_claim_rate": round(unsupported_claim_rate, 4),
        }

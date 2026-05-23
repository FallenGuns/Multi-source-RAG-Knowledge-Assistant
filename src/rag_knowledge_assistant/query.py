from __future__ import annotations

from dataclasses import dataclass

from .text import tokenize


@dataclass(frozen=True)
class QueryBundle:
    original: str
    rewritten: str
    subqueries: list[str]


class QueryRewriter:
    EXPANSIONS = {
        "f1": "F-1 visa international student immigration interview I-20 SEVIS",
        "f-1": "F-1 visa international student immigration interview I-20 SEVIS",
        "rag": "retrieval augmented generation knowledge retrieval citations",
        "scholarship": "scholarship financial aid grant funding tuition waiver",
        "scholarships": "scholarship financial aid grant funding tuition waiver",
        "doc": "document file PDF HTML Word DOCX",
        "docs": "document file PDF HTML Word DOCX",
    }

    def rewrite(self, question: str) -> QueryBundle:
        tokens = tokenize(question)
        expansions: list[str] = []
        for token in tokens:
            if token in self.EXPANSIONS:
                expansions.append(self.EXPANSIONS[token])
        rewritten = question.strip()
        if expansions:
            rewritten = f"{rewritten} {' '.join(expansions)}"

        subqueries = [question.strip()]
        if rewritten != question.strip():
            subqueries.append(rewritten)
        if tokens:
            subqueries.append(" ".join(tokens[:12]))
        seen: set[str] = set()
        unique: list[str] = []
        for query in subqueries:
            normalized = query.strip()
            if normalized and normalized not in seen:
                unique.append(normalized)
                seen.add(normalized)
        return QueryBundle(original=question, rewritten=rewritten, subqueries=unique)

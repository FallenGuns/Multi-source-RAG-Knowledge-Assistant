from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class SourceDocument:
    doc_id: str
    source_uri: str
    source_type: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "SourceDocument":
        return SourceDocument(
            doc_id=data["doc_id"],
            source_uri=data["source_uri"],
            source_type=data["source_type"],
            title=data["title"],
            text=data["text"],
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    source_uri: str
    source_type: str
    title: str
    text: str
    start_word: int
    end_word: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "Chunk":
        return Chunk(
            chunk_id=data["chunk_id"],
            doc_id=data["doc_id"],
            source_uri=data["source_uri"],
            source_type=data["source_type"],
            title=data["title"],
            text=data["text"],
            start_word=int(data["start_word"]),
            end_word=int(data["end_word"]),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class Evidence:
    citation_id: str
    chunk_id: str
    doc_id: str
    title: str
    source_uri: str
    source_type: str
    score: float
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

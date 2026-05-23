from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .chunking import chunk_documents
from .documents import Chunk, SourceDocument
from .embeddings import HashingEmbedder


@dataclass
class KnowledgeIndex:
    documents: list[SourceDocument]
    chunks: list[Chunk]
    embeddings: dict[str, list[float]]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "rag_knowledge_index.v1",
            "metadata": self.metadata,
            "documents": [document.to_dict() for document in self.documents],
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "embeddings": self.embeddings,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "KnowledgeIndex":
        if data.get("schema_version") != "rag_knowledge_index.v1":
            raise ValueError("Unsupported index schema_version")
        documents = [SourceDocument.from_dict(item) for item in data.get("documents", [])]
        chunks = [Chunk.from_dict(item) for item in data.get("chunks", [])]
        embeddings = {str(key): list(value) for key, value in data.get("embeddings", {}).items()}
        return KnowledgeIndex(
            documents=documents,
            chunks=chunks,
            embeddings=embeddings,
            metadata=dict(data.get("metadata", {})),
        )


def build_index(documents: list[SourceDocument], chunk_size: int = 140, overlap: int = 35, embedding_dim: int = 128) -> KnowledgeIndex:
    chunks = chunk_documents(documents, chunk_size=chunk_size, overlap=overlap)
    embedder = HashingEmbedder(dim=embedding_dim)
    embeddings = {chunk.chunk_id: embedder.embed(chunk.text) for chunk in chunks}
    return KnowledgeIndex(
        documents=documents,
        chunks=chunks,
        embeddings=embeddings,
        metadata={
            "chunk_size": chunk_size,
            "overlap": overlap,
            "embedding_backend": "HashingEmbedder",
            "embedding_dim": embedding_dim,
            "document_count": len(documents),
            "chunk_count": len(chunks),
        },
    )


def save_index(index: KnowledgeIndex, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(index.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def load_index(path: str | Path) -> KnowledgeIndex:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return KnowledgeIndex.from_dict(data)

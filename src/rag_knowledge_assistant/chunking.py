from __future__ import annotations

import hashlib

from .documents import Chunk, SourceDocument
from .text import tokenize


def chunk_document(document: SourceDocument, chunk_size: int = 140, overlap: int = 35) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    words = document.text.split()
    if not words:
        return []

    chunks: list[Chunk] = []
    start = 0
    ordinal = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        text = " ".join(words[start:end])
        digest = hashlib.sha256(f"{document.doc_id}:{ordinal}:{start}:{end}".encode("utf-8")).hexdigest()[:16]
        chunks.append(
            Chunk(
                chunk_id=digest,
                doc_id=document.doc_id,
                source_uri=document.source_uri,
                source_type=document.source_type,
                title=document.title,
                text=text,
                start_word=start,
                end_word=end,
                metadata={
                    **document.metadata,
                    "chunk_ordinal": ordinal,
                    "token_count": len(tokenize(text)),
                },
            )
        )
        if end == len(words):
            break
        start = end - overlap
        ordinal += 1
    return chunks


def chunk_documents(documents: list[SourceDocument], chunk_size: int = 140, overlap: int = 35) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, chunk_size=chunk_size, overlap=overlap))
    return chunks

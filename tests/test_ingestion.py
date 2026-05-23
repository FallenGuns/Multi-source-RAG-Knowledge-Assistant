from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rag_knowledge_assistant.chunking import chunk_documents
from rag_knowledge_assistant.loaders import load_file, load_sources
from rag_knowledge_assistant.store import build_index, load_index, save_index

ROOT = Path(__file__).resolve().parents[1]


class IngestionTests(unittest.TestCase):
    def test_loads_html_docx_pdf_and_markdown(self) -> None:
        docs = load_sources([ROOT / "examples" / "docs"])
        source_types = {doc.source_type for doc in docs}
        self.assertIn("html", source_types)
        self.assertIn("docx", source_types)
        self.assertIn("pdf", source_types)
        self.assertIn("markdown", source_types)
        joined = " ".join(doc.text for doc in docs)
        self.assertIn("F-1 visa interview", joined)
        self.assertIn("Graduate applicants", joined)
        self.assertIn("source tracking", joined)

    def test_chunks_preserve_source_metadata(self) -> None:
        doc = load_file(ROOT / "examples" / "docs" / "visa_requirements.html")
        chunks = chunk_documents([doc], chunk_size=40, overlap=10)
        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[0].source_uri, str(ROOT / "examples" / "docs" / "visa_requirements.html"))
        self.assertEqual(chunks[0].source_type, "html")
        self.assertIn("chunk_ordinal", chunks[0].metadata)

    def test_index_roundtrip(self) -> None:
        docs = load_sources([ROOT / "examples" / "docs"])
        index = build_index(docs, chunk_size=40, overlap=10)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "index.json"
            save_index(index, path)
            loaded = load_index(path)
        self.assertEqual(len(loaded.documents), len(index.documents))
        self.assertEqual(len(loaded.chunks), len(index.chunks))
        self.assertEqual(set(loaded.embeddings), set(index.embeddings))


if __name__ == "__main__":
    unittest.main()

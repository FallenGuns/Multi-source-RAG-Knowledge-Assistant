from __future__ import annotations

import hashlib
import html
import json
import re
import urllib.request
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree

from .documents import SourceDocument
from .text import normalize_text

SUPPORTED_SUFFIXES = {".pdf", ".html", ".htm", ".docx", ".txt", ".md"}


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._ignore_depth = 0
        self._title_depth = 0
        self._title_parts: list[str] = []
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg", "nav", "footer"}:
            self._ignore_depth += 1
        if tag.lower() == "title":
            self._title_depth += 1
        if tag.lower() in {"p", "div", "section", "article", "br", "li", "h1", "h2", "h3"}:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg", "nav", "footer"} and self._ignore_depth:
            self._ignore_depth -= 1
        if tag.lower() == "title" and self._title_depth:
            self._title_depth -= 1
        if tag.lower() in {"p", "div", "section", "article", "li", "h1", "h2", "h3"}:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._title_depth:
            self._title_parts.append(data)
        if not self._ignore_depth:
            self._parts.append(data)

    @property
    def text(self) -> str:
        return normalize_text(html.unescape(" ".join(self._parts)))

    @property
    def title(self) -> str:
        return normalize_text(" ".join(self._title_parts))


def _stable_doc_id(source_uri: str, text: str) -> str:
    digest = hashlib.sha256((source_uri + "\n" + text[:4096]).encode("utf-8", errors="ignore")).hexdigest()
    return digest[:16]


def _read_text(path: Path) -> str:
    return normalize_text(path.read_text(encoding="utf-8", errors="ignore"))


def _read_html(raw: str) -> tuple[str, str]:
    parser = _HTMLTextExtractor()
    parser.feed(raw)
    return parser.title, parser.text


def _read_docx(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            xml_bytes = archive.read("word/document.xml")
    except KeyError as exc:
        raise ValueError(f"DOCX file has no word/document.xml: {path}") from exc
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid DOCX file: {path}") from exc

    root = ElementTree.fromstring(xml_bytes)
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    parts: list[str] = []
    for elem in root.iter(namespace + "t"):
        if elem.text:
            parts.append(elem.text)
    return normalize_text(" ".join(parts))


def _extract_pdf_fallback(path: Path) -> str:
    raw = path.read_bytes().decode("latin-1", errors="ignore")
    matches = re.findall(r"\((.*?)\)\s*Tj", raw, flags=re.DOTALL)
    matches += re.findall(r"\((.*?)\)\s*TJ", raw, flags=re.DOTALL)
    if matches:
        decoded = [item.replace("\\(", "(").replace("\\)", ")") for item in matches]
        return normalize_text(" ".join(decoded))
    visible = re.sub(r"[^A-Za-z0-9\s.,;:!?\-/()]+", " ", raw)
    return normalize_text(visible)


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader  # type: ignore
    except Exception:
        return _extract_pdf_fallback(path)

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return normalize_text("\n".join(pages))


def _document_from_text(source_uri: str, source_type: str, title: str, text: str, metadata: dict[str, object] | None = None) -> SourceDocument:
    normalized = normalize_text(text)
    if not normalized:
        raise ValueError(f"No extractable text found in {source_uri}")
    final_title = title.strip() or Path(source_uri).name or source_uri
    return SourceDocument(
        doc_id=_stable_doc_id(source_uri, normalized),
        source_uri=source_uri,
        source_type=source_type,
        title=final_title,
        text=normalized,
        metadata=dict(metadata or {}),
    )


def load_file(path: str | Path) -> SourceDocument:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {file_path}")

    if suffix in {".txt", ".md"}:
        text = _read_text(file_path)
        title = file_path.stem.replace("_", " ").replace("-", " ").title()
        source_type = "markdown" if suffix == ".md" else "text"
    elif suffix in {".html", ".htm"}:
        raw = file_path.read_text(encoding="utf-8", errors="ignore")
        title, text = _read_html(raw)
        source_type = "html"
    elif suffix == ".docx":
        text = _read_docx(file_path)
        title = file_path.stem.replace("_", " ").replace("-", " ").title()
        source_type = "docx"
    elif suffix == ".pdf":
        text = _read_pdf(file_path)
        title = file_path.stem.replace("_", " ").replace("-", " ").title()
        source_type = "pdf"
    else:
        raise ValueError(f"Unsupported suffix: {suffix}")

    return _document_from_text(
        source_uri=str(file_path),
        source_type=source_type,
        title=title,
        text=text,
        metadata={"file_name": file_path.name, "suffix": suffix},
    )


def load_url(url: str, timeout: int = 15) -> SourceDocument:
    request = urllib.request.Request(url, headers={"User-Agent": "rag-knowledge-assistant/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        content_type = response.headers.get("Content-Type", "")
        raw_bytes = response.read()
    raw = raw_bytes.decode("utf-8", errors="ignore")
    if "html" in content_type or raw.lstrip().startswith("<"):
        title, text = _read_html(raw)
        source_type = "web_html"
    else:
        title = url
        text = raw
        source_type = "web_text"
    return _document_from_text(url, source_type, title, text, metadata={"content_type": content_type})


def iter_input_files(input_paths: Iterable[str | Path]) -> list[Path]:
    files: list[Path] = []
    for item in input_paths:
        path = Path(item)
        if path.is_dir():
            for suffix in SUPPORTED_SUFFIXES:
                files.extend(path.rglob(f"*{suffix}"))
        elif path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            files.append(path)
        elif path.exists():
            raise ValueError(f"Path exists but has unsupported type: {path}")
        else:
            raise FileNotFoundError(str(path))
    return sorted(set(files))


def load_sources(input_paths: Iterable[str | Path], urls: Iterable[str] = ()) -> list[SourceDocument]:
    documents: list[SourceDocument] = []
    for path in iter_input_files(input_paths):
        documents.append(load_file(path))
    for url in urls:
        documents.append(load_url(url))
    return documents


def read_jsonl(path: str | Path) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {path}") from exc
            items.append(data)
    return items

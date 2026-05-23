# Multi-source RAG Knowledge Assistant

When policy documents are split across PDFs, FAQs, school pages, and chat notes, people spend hours repeating manual copy-validate steps. This project addresses that by helping students and advisors query those mixed materials through one AI workflow.

This project is a multi-source RAG assistant over PDFs, HTML pages, Word documents, Markdown/text files, and web URLs. It is designed as an engineering sample for “knowledge work that is usually manual and repetitive”, and organizes retrieval + answer generation into auditable steps.

Key idea:
- Build a lightweight but complete pipeline that can answer from heterogeneous files.
- Keep every answer tied to source snippets and chunk IDs.
- Make retrieval quality observable before adding external model dependencies.

The default implementation is dependency-light and works offline. It uses a deterministic hashing dense embedder and heuristic reranking to keep first-step experiments stable and reproducible. Production-level embedding services, vector stores, and rerankers can be swapped in without changing the pipeline shape.

## Architecture

```text
PDF / HTML / DOCX / TXT / URL
        │
        ▼
Document Loader Agent
        │
        ▼
Chunking + Metadata Normalization
        │
        ▼
Index Builder
   ├── BM25 lexical index
   └── Dense hashing embeddings
        │
        ▼
Query Rewrite Agent
        │
        ▼
Hybrid Retriever
        │
        ▼
Reranker Agent
        │
        ▼
Citation Answer Agent
        │
        ▼
Answer Evaluation + RAGAS-style Metrics
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Build an index from the sample documents:

```bash
mkdir -p artifacts
rag-assistant ingest \
  --input examples/docs \
  --index artifacts/index.json
```

Ask a question:

```bash
rag-assistant ask \
  --index artifacts/index.json \
  --question "What documents are required for an F-1 visa interview?"
```

Run evaluation:

```bash
rag-assistant eval \
  --index artifacts/index.json \
  --questions examples/eval_questions.jsonl \
  --out artifacts/eval_metrics.json
```

Run tests:

```bash
python -m unittest discover -s tests -v
```

## Ingestion support

| Source type | Supported path / input | Implementation |
|---|---|---|
| PDF | `.pdf` | Uses `pypdf` when installed; otherwise uses a safe text-stream fallback for simple PDFs |
| HTML | `.html`, `.htm` | Built-in HTML parser removes scripts/styles/navigation noise |
| Word | `.docx` | Built-in OOXML parser extracts `word/document.xml` text |
| Text | `.txt`, `.md` | UTF-8 text reader |
| Web content | `--url https://...` or `--url-list urls.txt` | Uses `urllib.request` and then normalizes HTML/text |

## Retrieval design

Hybrid retrieval combines three scores:

1. **BM25 lexical score** for exact keyword matching.
2. **Dense embedding score** using deterministic hashing vectors.
3. **Reranker score** using query-context overlap, phrase coverage, and source metadata.

This keeps the demo runnable without external services while preserving the same control flow used by production RAG systems.

## Output example

```text
Question: What documents are required for an F-1 visa interview?

Answer:
- Students should prepare a passport, I-20, SEVIS fee receipt, admission letter, financial proof, and visa appointment confirmation. [S1]
- The assistant should avoid unsupported statements and cite retrieved policy or advising material. [S2]

Citations:
[S1] International Student Visa Checklist — examples/docs/visa_requirements.html
[S2] Advisor Operating Guide — examples/docs/advisor_guide.md

Evaluation:
faithfulness=0.91 citation_coverage=1.00 answer_relevancy=0.78
```

## Real-World Use Example

Advisor teams, student affairs offices, and support staff often handle questions like “What visa papers are required for 2-year exchange students this semester?” If the answer lives in multiple policy files, this workflow reduces the manual search cycle:

1. Ingest policy docs and website outputs in a single run.
2. Ask the real query once.
3. Receive an answer plus cited evidence references (`[Sx]`) for easy review.
4. Export metrics to validate whether the reply is consistently grounded.

## VS Code: apply and run locally (step-by-step)

### 1) Open project
In VS Code, use **File -> Open Folder...** and select:
- `/Users/loong/Desktop/ai-agent-projects-selected-3-v2/multi-source-rag-knowledge-assistant`

### 2) Create and use virtual environment
In VS Code terminal:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 3) Prepare documents
Put source files into `examples/docs/` (or point to your own folder path).

### 4) Build index

```bash
mkdir -p artifacts
rag-assistant ingest --input examples/docs --index artifacts/index.json
```

### 5) Ask a real question

```bash
rag-assistant ask --index artifacts/index.json --question "What documents are required for an F-1 visa interview?"
```

### 6) Evaluate output quality

```bash
rag-assistant eval --index artifacts/index.json --questions examples/eval_questions.jsonl --out artifacts/eval_metrics.json
```

### 7) Validate with tests

```bash
python -m unittest discover -s tests -v
```

## Project boundary (clear scope)

This project is engineered for experimentation and portfolio demonstration. It is intentionally conservative: it does not replace legal/admission experts, and it uses lightweight retrieval defaults for repeatable runs.

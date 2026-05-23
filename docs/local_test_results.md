# Local Test Results

Executed in the artifact build environment.

```text
PYTHONPATH=src python -m unittest discover -s tests -v

Ran 8 tests
OK
```

CLI smoke coverage:

```text
PYTHONPATH=src python -m rag_knowledge_assistant ingest --input examples/docs --index artifacts/index.json
PYTHONPATH=src python -m rag_knowledge_assistant ask --index artifacts/index.json --question "What documents are required for an F-1 visa interview?" --json
PYTHONPATH=src python -m rag_knowledge_assistant eval --index artifacts/index.json --questions examples/eval_questions.jsonl --out artifacts/eval_metrics.json
```

All three CLI flows completed successfully.

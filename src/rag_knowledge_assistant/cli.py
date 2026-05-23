from __future__ import annotations

import argparse
import json
from pathlib import Path

from .answer import CitationAnswerGenerator
from .loaders import load_sources, read_jsonl
from .metrics import evaluate_questions, save_metrics
from .retrieval import HybridRetriever
from .store import build_index, load_index, save_index


def _read_url_list(path: str | None) -> list[str]:
    if not path:
        return []
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip() and not line.strip().startswith("#")]


def cmd_ingest(args: argparse.Namespace) -> int:
    urls = list(args.url or []) + _read_url_list(args.url_list)
    documents = load_sources(args.input, urls=urls)
    index = build_index(documents, chunk_size=args.chunk_size, overlap=args.overlap, embedding_dim=args.embedding_dim)
    save_index(index, args.index)
    print(
        json.dumps(
            {
                "status": "ok",
                "index": args.index,
                "document_count": len(index.documents),
                "chunk_count": len(index.chunks),
                "embedding_backend": index.metadata["embedding_backend"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    index = load_index(args.index)
    retriever = HybridRetriever(index)
    evidences, debug = retriever.retrieve(args.question, top_k=args.top_k)
    answer = CitationAnswerGenerator().generate(args.question, evidences, debug)
    payload = answer.to_dict()
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Question: {answer.question}\n")
        print("Answer:")
        print(answer.answer)
        print("\nCitations:")
        for citation in answer.citations:
            print(f"[{citation['citation_id']}] {citation['title']} — {citation['source_uri']} (chunk={citation['chunk_id']}, score={citation['score']})")
        print("\nEvaluation:")
        print(" ".join(f"{key}={value}" for key, value in answer.evaluation.items()))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    index = load_index(args.index)
    questions = read_jsonl(args.questions)
    metrics = evaluate_questions(index, questions, top_k=args.top_k)
    save_metrics(metrics, args.out)
    print(json.dumps({"status": "ok", "out": args.out, "aggregate": metrics["aggregate"]}, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-assistant", description="Multi-source RAG Knowledge Assistant")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Ingest files and URLs into a JSON knowledge index")
    ingest.add_argument("--input", nargs="+", required=True, help="File or directory paths containing PDF, HTML, DOCX, TXT, or MD sources")
    ingest.add_argument("--url", action="append", default=[], help="Web URL to ingest. Can be passed multiple times.")
    ingest.add_argument("--url-list", default=None, help="Text file containing one URL per line")
    ingest.add_argument("--index", required=True, help="Output index JSON path")
    ingest.add_argument("--chunk-size", type=int, default=140)
    ingest.add_argument("--overlap", type=int, default=35)
    ingest.add_argument("--embedding-dim", type=int, default=128)
    ingest.set_defaults(func=cmd_ingest)

    ask = subparsers.add_parser("ask", help="Ask a citation-grounded question against an index")
    ask.add_argument("--index", required=True, help="Index JSON path")
    ask.add_argument("--question", required=True, help="User question")
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--json", action="store_true", help="Print raw JSON response")
    ask.set_defaults(func=cmd_ask)

    evaluate = subparsers.add_parser("eval", help="Run RAGAS-style evaluation over JSONL questions")
    evaluate.add_argument("--index", required=True, help="Index JSON path")
    evaluate.add_argument("--questions", required=True, help="JSONL file with question/reference_answer/expected_sources")
    evaluate.add_argument("--out", required=True, help="Output metrics JSON path")
    evaluate.add_argument("--top-k", type=int, default=5)
    evaluate.set_defaults(func=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluation import run_evaluation
from logging_utils import configure_logging
from rag_service import build_service


def ask_question(question: str, top_k: int) -> None:
    service = build_service()
    result = service.ask(question=question, top_k=top_k)
    print("Answer:")
    print(result["answer"])
    print("\nCitations:")
    for citation in result["citations"]:
        print(f"- [{citation['citation_number']}] {citation['source']} ({citation['chunk_id']})")


def ingest_documents() -> None:
    service = build_service()
    summary = service.rebuild_index()
    print(json.dumps(summary, indent=2))


def show_metrics() -> None:
    service = build_service()
    print(json.dumps(service.compute_runtime_metrics(), indent=2))


def main() -> None:
    configure_logging()

    parser = argparse.ArgumentParser(description="Production-style engineering RAG application")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("ingest", help="Process all documents and rebuild the vector index")

    ask_parser = subparsers.add_parser("ask", help="Ask a question against the indexed corpus")
    ask_parser.add_argument("question", help="Question to ask")
    ask_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")

    evaluate_parser = subparsers.add_parser("evaluate", help="Run retrieval evaluation and save a report")
    evaluate_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")

    subparsers.add_parser("metrics", help="Print computed runtime metrics")

    serve_parser = subparsers.add_parser("serve", help="Launch the FastAPI application")
    serve_parser.add_argument(
        "--host",
        default=os.getenv("HOST", "127.0.0.1"),
        help="Host interface to bind",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", "8012")),
        help="Port to serve on",
    )

    args = parser.parse_args()

    if args.command == "ingest":
        ingest_documents()
    elif args.command == "ask":
        ask_question(args.question, top_k=args.top_k)
    elif args.command == "evaluate":
        report = run_evaluation(top_k=args.top_k)
        print(json.dumps(report, indent=2))
    elif args.command == "metrics":
        show_metrics()
    elif args.command == "serve":
        try:
            import uvicorn
        except ModuleNotFoundError as exc:
            raise SystemExit(
                "uvicorn is not installed. Run `python -m pip install -r requirements.txt` first."
            ) from exc

        uvicorn.run("src.api:create_app", host=args.host, port=args.port, factory=True, reload=False)


if __name__ == "__main__":
    main()

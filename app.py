from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate import main as evaluate_main
from ingest import main as ingest_main
from rag_pipeline import EngineeringRAG
from server import run_server


def ask_question(question: str) -> None:
    rag = EngineeringRAG()
    response = rag.answer(question)
    print("Answer:")
    print(response["answer"])
    print("\nCitations:")
    for citation in response["citations"]:
        print(f"- {citation['chunk_id']} ({citation['source']}, score={citation['score']})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Engineering knowledge RAG demo")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("ingest", help="Process the raw corpus into chunks")

    ask_parser = subparsers.add_parser("ask", help="Ask a question against the local corpus")
    ask_parser.add_argument("question", help="Question to ask")

    subparsers.add_parser("evaluate", help="Run retrieval evaluation")

    serve_parser = subparsers.add_parser("serve", help="Launch the local web app")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind")
    serve_parser.add_argument("--port", type=int, default=8000, help="Port to serve on")

    args = parser.parse_args()

    if args.command == "ingest":
        ingest_main()
    elif args.command == "ask":
        ask_question(args.question)
    elif args.command == "evaluate":
        evaluate_main()
    elif args.command == "serve":
        run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()

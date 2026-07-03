from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from rag_pipeline import EngineeringRAG


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = PROJECT_ROOT / "static"


def _json_response(handler: BaseHTTPRequestHandler, payload: dict, status: int = HTTPStatus.OK) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _guess_content_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".css":
        return "text/css; charset=utf-8"
    if suffix == ".js":
        return "application/javascript; charset=utf-8"
    if suffix == ".json":
        return "application/json; charset=utf-8"
    return "text/html; charset=utf-8"


class RAGRequestHandler(BaseHTTPRequestHandler):
    rag = EngineeringRAG()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            _json_response(self, {"status": "ok", "documents": len(self.rag.chunks)})
            return

        if parsed.path == "/api/corpus":
            sources = sorted({chunk["source"] for chunk in self.rag.chunks})
            _json_response(self, {"sources": sources, "chunks": len(self.rag.chunks)})
            return

        self._serve_static(parsed.path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/ask":
            _json_response(self, {"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            _json_response(self, {"error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
            return

        question = str(payload.get("question", "")).strip()
        if not question:
            _json_response(self, {"error": "Question is required"}, status=HTTPStatus.BAD_REQUEST)
            return

        top_k_raw = payload.get("top_k", 3)
        try:
            top_k = max(1, min(int(top_k_raw), 5))
        except (TypeError, ValueError):
            top_k = 3

        response = self.rag.answer(question, top_k=top_k)
        retrieved = self.rag.retrieve(question, top_k=top_k)
        _json_response(
            self,
            {
                "question": question,
                "answer": response["answer"],
                "citations": response["citations"],
                "retrieved_chunks": retrieved,
            },
        )

    def _serve_static(self, request_path: str) -> None:
        target = "index.html" if request_path in {"/", ""} else request_path.lstrip("/")
        file_path = (STATIC_DIR / target).resolve()
        if STATIC_DIR not in file_path.parents and file_path != STATIC_DIR:
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        if not file_path.exists() or file_path.is_dir():
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        body = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", _guess_content_type(file_path))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), RAGRequestHandler)
    print(f"Engineering Knowledge Platform available at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()

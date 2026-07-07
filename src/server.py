from __future__ import annotations

import json
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from ingest import rebuild_corpus
from rag_pipeline import EngineeringRAG


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = PROJECT_ROOT / "static"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
UPLOADED_RAW_DIR = PROJECT_ROOT / "data" / "uploaded_raw"
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"


def _bundled_python_path() -> Path:
    return Path.home() / ".cache" / "codex-runtimes" / "codex-primary-runtime" / "dependencies" / "python"


def _extract_pdf_text(pdf_path: Path) -> str:
    bundled_path = str(_bundled_python_path())
    try:
        import sys

        if bundled_path not in sys.path and Path(bundled_path).exists():
            sys.path.insert(0, bundled_path)
    except Exception:
        pass

    errors: list[str] = []

    try:
        from pypdf import PdfReader

        with pdf_path.open("rb") as file:
            reader = PdfReader(file)
            pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(page.strip() for page in pages if page.strip())
        if text.strip():
            return text
        errors.append("pypdf extracted no text")
    except Exception as exc:
        errors.append(f"pypdf: {exc}")

    try:
        import pdfplumber

        with pdfplumber.open(str(pdf_path)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        text = "\n\n".join(page.strip() for page in pages if page.strip())
        if text.strip():
            return text
        errors.append("pdfplumber extracted no text")
    except Exception as exc:
        errors.append(f"pdfplumber: {exc}")

    raise RuntimeError(
        "Unable to extract text from the PDF. "
        "Install pypdf or pdfplumber, or upload a text-based PDF. "
        + " | ".join(errors)
    )


def _slugify_filename(name: str) -> str:
    cleaned = Path(name).stem.lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
    return cleaned or "uploaded_document"


def _write_uploaded_text_file(stem: str, text: str) -> Path:
    UPLOADED_RAW_DIR.mkdir(parents=True, exist_ok=True)
    candidate = UPLOADED_RAW_DIR / f"{stem}.txt"
    counter = 1
    while candidate.exists():
        candidate = UPLOADED_RAW_DIR / f"{stem}_{counter}.txt"
        counter += 1
    candidate.write_text(text, encoding="utf-8")
    return candidate


def _clear_directory(directory: Path, pattern: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for file_path in directory.glob(pattern):
        if file_path.is_file():
            file_path.unlink()


def _parse_uploaded_pdf(body: bytes, content_type: str) -> tuple[str, bytes]:
    match = re.search(r'boundary="?([^";]+)"?', content_type)
    if not match:
        raise ValueError("Missing multipart boundary.")

    boundary = match.group(1).encode("utf-8")
    marker = b"--" + boundary
    parts = body.split(marker)

    for part in parts:
        segment = part.strip()
        if not segment or segment == b"--":
            continue
        if segment.endswith(b"--"):
            segment = segment[:-2].rstrip()

        if b"\r\n\r\n" not in segment:
            continue

        header_bytes, file_bytes = segment.split(b"\r\n\r\n", 1)
        headers = header_bytes.decode("utf-8", errors="ignore")
        if 'name="file"' not in headers:
            continue

        filename_match = re.search(r'filename="([^"]+)"', headers)
        filename = filename_match.group(1) if filename_match else "uploaded.pdf"
        return filename, file_bytes.rstrip(b"\r\n")

    raise ValueError("No PDF file was found in the multipart request.")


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

    @classmethod
    def refresh_rag(cls) -> None:
        rebuild_corpus()
        cls.rag = EngineeringRAG()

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
        if parsed.path == "/api/upload-pdf":
            self._handle_pdf_upload()
            return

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

    def _handle_pdf_upload(self) -> None:
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            _json_response(
                self,
                {"error": "Upload requests must use multipart/form-data."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length)
        try:
            filename, pdf_bytes = _parse_uploaded_pdf(raw_body, content_type)
        except ValueError as exc:
            _json_response(self, {"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        if not filename.lower().endswith(".pdf"):
            _json_response(self, {"error": "Only PDF files are supported."}, status=HTTPStatus.BAD_REQUEST)
            return

        # Keep the base corpus in data/raw untouched and refresh only the uploaded working set.
        _clear_directory(UPLOAD_DIR, "*.pdf")
        _clear_directory(UPLOADED_RAW_DIR, "*.txt")

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        pdf_stem = _slugify_filename(filename)
        pdf_target = UPLOAD_DIR / f"{pdf_stem}.pdf"
        counter = 1
        while pdf_target.exists():
            pdf_target = UPLOAD_DIR / f"{pdf_stem}_{counter}.pdf"
            counter += 1

        pdf_target.write_bytes(pdf_bytes)

        try:
            extracted_text = _extract_pdf_text(pdf_target)
            txt_target = _write_uploaded_text_file(pdf_target.stem, extracted_text)
            self.__class__.refresh_rag()
        except Exception as exc:
            _json_response(
                self,
                {"error": f"PDF upload succeeded, but text extraction failed: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return

        sources = sorted({chunk["source"] for chunk in self.__class__.rag.chunks})
        _json_response(
            self,
            {
                "message": "PDF uploaded and indexed successfully. Previous uploaded PDF data was refreshed.",
                "pdf_file": pdf_target.name,
                "text_file": txt_target.name,
                "sources": sources,
                "chunks": len(self.__class__.rag.chunks),
            },
            status=HTTPStatus.CREATED,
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

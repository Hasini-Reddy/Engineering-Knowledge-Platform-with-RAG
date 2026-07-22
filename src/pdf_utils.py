from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def extract_pdf_pages(pdf_path: Path) -> tuple[list[str], str]:
    errors: list[str] = []

    try:
        from pypdf import PdfReader

        with pdf_path.open("rb") as file:
            reader = PdfReader(file)
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
        if any(pages):
            return pages, "pypdf"
        errors.append("pypdf extracted no text")
    except Exception as exc:
        errors.append(f"pypdf: {exc}")

    try:
        import pdfplumber

        with pdfplumber.open(str(pdf_path)) as pdf:
            pages = [(page.extract_text() or "").strip() for page in pdf.pages]
        if any(pages):
            return pages, "pdfplumber"
        errors.append("pdfplumber extracted no text")
    except Exception as exc:
        errors.append(f"pdfplumber: {exc}")

    raise RuntimeError(
        "Unable to extract text from the PDF. Install pypdf or pdfplumber, "
        "or upload a text-based PDF. " + " | ".join(errors)
    )

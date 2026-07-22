from __future__ import annotations

"""Compatibility helpers for ingestion.

The original project used this module to build ``data/processed/chunks.json`` for a
TF-IDF pipeline. The upgraded system now rebuilds a semantic index through
``RAGService`` while keeping the legacy artifact available.
"""

import json
from pathlib import Path
from typing import Any

from rag_service import build_service


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHUNK_FILE = PROCESSED_DIR / "chunks.json"


def rebuild_corpus() -> list[dict[str, Any]]:
    """Rebuild the active semantic index and emit a legacy chunk artifact."""

    service = build_service()
    service.rebuild_index()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    legacy_chunks = [
        {
            "chunk_id": chunk.chunk_id,
            "source": chunk.source_filename,
            "text": chunk.text,
        }
        for chunk in service.chunk_records
    ]
    CHUNK_FILE.write_text(json.dumps(legacy_chunks, indent=2), encoding="utf-8")
    return legacy_chunks


def main() -> None:
    chunks = rebuild_corpus()
    print(f"Saved {len(chunks)} legacy-compatible chunks to {CHUNK_FILE}")


if __name__ == "__main__":
    main()

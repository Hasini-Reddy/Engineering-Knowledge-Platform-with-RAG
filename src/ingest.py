from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable


RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
UPLOADED_RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "uploaded_raw"
PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
CHUNK_FILE = PROCESSED_DIR / "chunks.json"


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str


def normalize_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{2,}", "\n\n", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def split_into_chunks(text: str, source: str, chunk_size: int = 420, overlap: int = 80) -> Iterable[Chunk]:
    cleaned = normalize_text(text)
    blocks = [block.strip() for block in cleaned.split("\n\n") if block.strip()]
    current = ""
    index = 1
    for block in blocks:
        candidate = block if not current else f"{current}\n\n{block}"
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            yield Chunk(
                chunk_id=f"{Path(source).stem}-{index}",
                source=source,
                text=current,
            )
            index += 1

        if len(block) <= chunk_size:
            current = block
            continue

        words = block.split()
        segment = []
        for word in words:
            proposal = " ".join(segment + [word]).strip()
            if len(proposal) > chunk_size and segment:
                yield Chunk(
                    chunk_id=f"{Path(source).stem}-{index}",
                    source=source,
                    text=" ".join(segment),
                )
                index += 1
                segment = [word]
            else:
                segment.append(word)
        current = " ".join(segment)

    if current:
        yield Chunk(
            chunk_id=f"{Path(source).stem}-{index}",
            source=source,
            text=current,
        )


def build_chunks() -> list[Chunk]:
    chunks: list[Chunk] = []
    for source_dir in (RAW_DIR, UPLOADED_RAW_DIR):
        if not source_dir.exists():
            continue
        for file_path in sorted(source_dir.glob("*.txt")):
            text = file_path.read_text(encoding="utf-8")
            chunks.extend(split_into_chunks(text, file_path.name))
    return chunks


def save_chunks(chunks: list[Chunk]) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    payload = [asdict(chunk) for chunk in chunks]
    CHUNK_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def rebuild_corpus() -> list[Chunk]:
    chunks = build_chunks()
    save_chunks(chunks)
    return chunks


def main() -> None:
    chunks = rebuild_corpus()
    print(f"Saved {len(chunks)} chunks to {CHUNK_FILE}")


if __name__ == "__main__":
    main()

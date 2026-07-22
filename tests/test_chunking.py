from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chunking import RecursiveChunker


def test_recursive_chunker_creates_multiple_chunks() -> None:
    chunker = RecursiveChunker(chunk_size=40, chunk_overlap=8, separators=["\n\n", "\n", " "])
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    chunks = chunker.split_text(text)
    assert len(chunks) >= 2
    assert all(chunk.strip() for chunk in chunks)

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import load_config
from rag_service import RAGService


def test_hybrid_retrieval_returns_component_scores() -> None:
    service = RAGService(load_config(PROJECT_ROOT))
    results = service.retrieve_with_metadata("What does the manual say about controller response lag?", top_k=3)
    assert results
    assert {"chunk", "dense_score", "bm25_score", "fused_score"}.issubset(results[0].keys())
    assert any(item["dense_score"] > 0 for item in results)

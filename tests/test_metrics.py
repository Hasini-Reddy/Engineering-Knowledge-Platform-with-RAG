from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_service import build_service


def test_runtime_metrics_have_expected_keys() -> None:
    service = build_service()
    metrics = service.compute_runtime_metrics()
    expected = {
        "indexed_documents",
        "total_chunks",
        "embedding_dimension",
        "vector_database",
        "api_count",
        "average_retrieval_latency_ms",
        "average_answer_latency_ms",
    }
    assert expected.issubset(metrics.keys())

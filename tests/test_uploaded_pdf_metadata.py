from pathlib import Path
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import AppConfig
from rag_service import RAGService


def test_uploaded_pdf_json_preserves_page_numbers(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    uploaded_raw_dir = tmp_path / "uploaded_raw"
    uploads_dir = tmp_path / "uploads"
    processed_dir = tmp_path / "processed"
    index_dir = tmp_path / "index"
    reports_dir = tmp_path / "reports"
    raw_dir.mkdir()
    uploaded_raw_dir.mkdir()
    uploads_dir.mkdir()
    processed_dir.mkdir()
    index_dir.mkdir()
    reports_dir.mkdir()

    payload = {
        "source_filename": "sample.pdf",
        "source_path": str(uploads_dir / "sample.pdf"),
        "pages": [
            {"page_number": 1, "text": "Alpha beta gamma delta."},
            {"page_number": 2, "text": "Epsilon zeta eta theta."},
        ],
    }
    (uploaded_raw_dir / "sample.json").write_text(json.dumps(payload), encoding="utf-8")

    config = AppConfig(
        project_root=tmp_path,
        raw_dir=raw_dir,
        uploaded_raw_dir=uploaded_raw_dir,
        uploads_dir=uploads_dir,
        processed_dir=processed_dir,
        index_dir=index_dir,
        reports_dir=reports_dir,
        api_prefix="/api",
        app_name="Test App",
        chunk_size=100,
        chunk_overlap=0,
        chunk_separators=["\n\n", "\n", ". ", " "],
        default_top_k=5,
        retrieval_candidate_pool=20,
        embedding_model_name="missing-local-model",
        enable_hybrid_retrieval=True,
        reranker_model_name="disabled-reranker",
        vector_store_preference="numpy",
        enable_reranking=False,
        llm_provider="extractive",
        llm_model="local-extractive",
        openai_api_key="",
        openai_base_url="",
        ollama_base_url="http://localhost:11434",
        llm_temperature=0.0,
        max_conversation_turns=4,
        max_context_chunks=5,
        log_level="INFO",
    )

    service = RAGService(config)

    page_numbers = [chunk.page_number for chunk in service.chunk_records]
    assert page_numbers == [1, 2]
    assert all(chunk.source_filename == "sample.pdf" for chunk in service.chunk_records)

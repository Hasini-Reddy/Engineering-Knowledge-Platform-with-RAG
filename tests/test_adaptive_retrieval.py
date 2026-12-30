from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from adaptive_retrieval import (
    WeightProfile,
    classify_query,
    fuse_scores,
    normalize_scores,
    select_weights,
)
import api as api_module
from config import AppConfig
from models import ChunkRecord
from rag_service import RAGService


def _make_chunk(
    chunk_id: str,
    doc_id: str,
    source: str,
    text: str,
    page: int | None = 1,
    is_uploaded: bool = True,
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        document_id=doc_id,
        source_filename=source,
        source_path=f"/tmp/{source}",
        source_type="pdf-extracted" if is_uploaded else "text",
        text=text,
        page_number=page,
        chunk_index=1,
        metadata={"is_uploaded": is_uploaded, "page_number": page},
    )


def _make_config(tmp_path: Path, vector_store: str = "numpy", retrieval_mode: str = "adaptive") -> AppConfig:
    raw_dir = tmp_path / "raw"
    uploaded_raw_dir = tmp_path / "uploaded_raw"
    uploads_dir = tmp_path / "uploads"
    processed_dir = tmp_path / "processed"
    index_dir = tmp_path / "index"
    reports_dir = tmp_path / "reports"
    for directory in (raw_dir, uploaded_raw_dir, uploads_dir, processed_dir, index_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)

    (raw_dir / "base_manual.txt").write_text(
        "Controller response lag review compares command signals and actuator deflection timing. "
        "Code ERR_42 indicates hydraulic pressure drop on the secondary loop.",
        encoding="utf-8",
    )
    (uploaded_raw_dir / "avionics_spec.json").write_text(
        json.dumps(
            {
                "source_filename": "avionics_spec.pdf",
                "source_path": str(uploads_dir / "avionics_spec.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": "MIL-STD-810 vibration testing procedure applies to avionics chassis mounts.",
                    },
                    {
                        "page_number": 2,
                        "text": "Conceptual overview of redundancy explains graceful degradation during bus faults.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (uploaded_raw_dir / "thermal_report.json").write_text(
        json.dumps(
            {
                "source_filename": "thermal_report.pdf",
                "source_path": str(uploads_dir / "thermal_report.pdf"),
                "pages": [
                    {
                        "page_number": 3,
                        "text": "Thermal runaway mitigation relies on ceramic barriers and passive heat dissipation.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    return AppConfig(
        project_root=tmp_path,
        raw_dir=raw_dir,
        uploaded_raw_dir=uploaded_raw_dir,
        uploads_dir=uploads_dir,
        processed_dir=processed_dir,
        index_dir=index_dir,
        reports_dir=reports_dir,
        api_prefix="/api",
        app_name="Test App",
        chunk_size=300,
        chunk_overlap=0,
        chunk_separators=["\n\n", "\n", ". ", " "],
        default_top_k=5,
        retrieval_candidate_pool=20,
        embedding_model_name="missing-local-model",
        enable_hybrid_retrieval=True,
        reranker_model_name="disabled-reranker",
        vector_store_preference=vector_store,
        enable_reranking=False,
        llm_provider="extractive",
        llm_model="local-extractive",
        openai_api_key="",
        openai_base_url="",
        ollama_base_url="http://localhost:11434",
        llm_temperature=0.0,
        max_context_chunks=5,
        max_conversation_turns=4,
        log_level="INFO",
        enable_adaptive_retrieval=True,
        retrieval_mode=retrieval_mode,
        score_normalization="minmax",
    )


def test_query_classification_categories_and_edge_cases() -> None:
    assert classify_query("MIL-STD-810").query_type == "keyword"
    assert classify_query("ERR_42 fault").query_type == "keyword"
    assert classify_query('"delayed pitch response"').query_type == "keyword"
    assert classify_query("avionics_spec.pdf").query_type == "keyword"
    assert classify_query("actuator lag").query_type == "keyword"

    assert (
        classify_query("How do engineers distinguish turbulence-driven oscillation from controller instability?").query_type
        == "semantic"
    )
    assert classify_query("Explain why graceful degradation improves fault tolerance").query_type == "semantic"
    assert classify_query("What conditions suggest an event should be escalated for review?").query_type == "semantic"

    assert classify_query("Explain how MIL-STD-810 addresses vibration testing").query_type == "mixed"
    assert classify_query("Compare BM25 and FAISS for A320 manual lookup").query_type == "mixed"

    assert classify_query("").query_type == "mixed"
    assert classify_query("   ").query_type == "mixed"


def test_weight_selection_and_normalization() -> None:
    kw = select_weights(classify_query("MIL-STD-810"), mode="adaptive")
    assert kw.bm25_weight == pytest.approx(0.7)
    assert kw.dense_weight == pytest.approx(0.3)

    sem = select_weights(classify_query("How do engineers prevent thermal runaway?"), mode="adaptive")
    assert sem.bm25_weight == pytest.approx(0.3)
    assert sem.dense_weight == pytest.approx(0.7)

    mix = select_weights(classify_query("Explain how MIL-STD-810 handles vibration"), mode="adaptive")
    assert mix.bm25_weight == pytest.approx(0.5)
    assert mix.dense_weight == pytest.approx(0.5)

    fixed = select_weights(classify_query("MIL-STD-810"), mode="fixed")
    assert fixed.bm25_weight == pytest.approx(0.5)
    assert fixed.dense_weight == pytest.approx(0.5)

    # Custom unnormalized weights should be normalized to sum to 1.0
    custom = select_weights(
        classify_query("MIL-STD-810"),
        mode="adaptive",
        adaptive_weights={"keyword": {"bm25": 4.0, "dense": 1.0}, "semantic": {"bm25": 1.0, "dense": 4.0}, "mixed": {"bm25": 1.0, "dense": 1.0}},
    )
    assert custom.bm25_weight == pytest.approx(0.8)
    assert custom.dense_weight == pytest.approx(0.2)

    with pytest.raises(ValueError, match="Unsupported retrieval mode"):
        select_weights(classify_query("test"), mode="invalid_mode")


def test_score_normalization_minmax_max_and_edge_cases() -> None:
    assert normalize_scores({}, method="minmax") == {}
    assert normalize_scores({"a": 5.0}, method="minmax") == {"a": 1.0}
    assert normalize_scores({"a": 0.0}, method="minmax") == {"a": 0.0}
    assert normalize_scores({"a": 3.0, "b": 3.0}, method="minmax") == {"a": 1.0, "b": 1.0}

    mm_neg = normalize_scores({"a": -0.2, "b": 0.2, "c": 0.6}, method="minmax")
    assert mm_neg["a"] == pytest.approx(0.0)
    assert mm_neg["b"] == pytest.approx(0.5)
    assert mm_neg["c"] == pytest.approx(1.0)

    mx = normalize_scores({"a": -1.0, "b": 2.0, "c": 4.0}, method="max")
    assert mx["a"] == pytest.approx(0.0)
    assert mx["b"] == pytest.approx(0.5)
    assert mx["c"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="Unsupported normalization method"):
        normalize_scores({"a": 1.0}, method="zscore")


def test_adaptive_fusion_math_and_metadata_preservation() -> None:
    c1 = _make_chunk("doc1-1", "doc1", "doc1.pdf", "Alpha MIL-STD-810", page=2)
    c2 = _make_chunk("doc2-1", "doc2", "doc2.pdf", "Beta conceptual overview", page=5)

    dense_results = [(c1, 0.2), (c2, 0.8)]  # minmax -> c1: 0.0, c2: 1.0
    bm25_results = [(c1, 10.0), (c2, 2.0)]  # minmax -> c1: 1.0, c2: 0.0

    # Keyword weights (BM25 0.70, dense 0.30) should rank c1 first.
    kw_fused = fuse_scores(
        dense_results,
        bm25_results,
        WeightProfile(bm25_weight=0.7, dense_weight=0.3),
        normalization_method="minmax",
        query_type="keyword",
        retrieval_mode="adaptive",
    )
    assert kw_fused[0]["chunk"].chunk_id == "doc1-1"
    assert kw_fused[0]["fused_score"] == pytest.approx(0.7)
    assert kw_fused[1]["fused_score"] == pytest.approx(0.3)
    assert kw_fused[0]["chunk"].document_id == "doc1"
    assert kw_fused[0]["chunk"].source_filename == "doc1.pdf"
    assert kw_fused[0]["chunk"].page_number == 2
    assert kw_fused[0]["query_type"] == "keyword"
    assert kw_fused[0]["retrieval_mode"] == "adaptive"
    assert kw_fused[0]["bm25_weight"] == pytest.approx(0.7)
    assert kw_fused[0]["dense_weight"] == pytest.approx(0.3)
    assert kw_fused[0]["normalized_bm25_score"] == pytest.approx(1.0)
    assert kw_fused[0]["normalized_dense_score"] == pytest.approx(0.0)

    # Semantic weights (BM25 0.30, dense 0.70) should flip ranking to c2 first.
    sem_fused = fuse_scores(
        dense_results,
        bm25_results,
        WeightProfile(bm25_weight=0.3, dense_weight=0.7),
        normalization_method="minmax",
        query_type="semantic",
        retrieval_mode="adaptive",
    )
    assert sem_fused[0]["chunk"].chunk_id == "doc2-1"
    assert sem_fused[0]["fused_score"] == pytest.approx(0.7)
    assert sem_fused[1]["fused_score"] == pytest.approx(0.3)


def test_classification_uses_raw_question_not_conversation_context(tmp_path: Path) -> None:
    service = RAGService(_make_config(tmp_path))
    long_history = (
        "Previous question: How do engineers explain conceptual redundancy and why does "
        "turbulence-driven oscillation differ from controller instability?"
    )
    results = service.retrieve_with_metadata(
        "ERR_42",
        top_k=3,
        conversation_context=long_history,
        retrieval_mode="adaptive",
    )
    assert results
    assert results[0]["query_type"] == "keyword"
    assert results[0]["bm25_weight"] == pytest.approx(0.7)
    assert results[0]["dense_weight"] == pytest.approx(0.3)


@pytest.mark.parametrize(
    "vector_backend",
    ["numpy"] + (["faiss"] if importlib.util.find_spec("faiss") is not None else []),
)
def test_three_modes_and_cross_document_retrieval(tmp_path: Path, vector_backend: str) -> None:
    if vector_backend == "faiss" and importlib.util.find_spec("torch") is not None:
        # On macOS, importing FAISS's libomp before torch can trigger an OpenMP segfault during encoding.
        import torch  # noqa: F401

    service = RAGService(_make_config(tmp_path, vector_store=vector_backend))
    assert service.vector_store.backend_name == vector_backend

    query = "MIL-STD-810"
    rrf = service.retrieve_with_metadata(query, top_k=3, retrieval_mode="legacy_rrf")
    fixed = service.retrieve_with_metadata(query, top_k=3, retrieval_mode="fixed")
    adaptive = service.retrieve_with_metadata(query, top_k=3, retrieval_mode="adaptive")

    # Verify legacy_rrf preserves unweighted RRF metadata
    assert rrf[0]["retrieval_mode"] == "legacy_rrf"
    assert rrf[0]["bm25_weight"] is None
    assert rrf[0]["dense_weight"] is None
    assert rrf[0]["normalized_bm25_score"] is None
    assert rrf[0]["fused_score"] <= (1.0 / 61 + 1.0 / 61) + 1e-9

    # Verify fixed uses 0.50 / 0.50
    assert fixed[0]["retrieval_mode"] == "fixed"
    assert fixed[0]["bm25_weight"] == pytest.approx(0.5)
    assert fixed[0]["dense_weight"] == pytest.approx(0.5)

    # Verify adaptive selects keyword weights 0.70 / 0.30
    assert adaptive[0]["retrieval_mode"] == "adaptive"
    assert adaptive[0]["query_type"] == "keyword"
    assert adaptive[0]["bm25_weight"] == pytest.approx(0.7)
    assert adaptive[0]["dense_weight"] == pytest.approx(0.3)

    # Cross-document check with page metadata preserved
    cross = service.retrieve_with_metadata(
        "Explain how MIL-STD-810 vibration and thermal runaway ceramic barriers relate",
        top_k=5,
        retrieval_mode="adaptive",
    )
    sources = {item["chunk"].source_filename for item in cross}
    assert "avionics_spec.pdf" in sources
    assert "thermal_report.pdf" in sources
    for item in cross:
        if item["chunk"].source_filename == "avionics_spec.pdf":
            assert item["chunk"].page_number in {1, 2}
        if item["chunk"].source_filename == "thermal_report.pdf":
            assert item["chunk"].page_number == 3


def test_compare_retrieval_modes_reports_all_three_baselines(tmp_path: Path) -> None:
    service = RAGService(_make_config(tmp_path))
    eval_set = [
        {"query": "ERR_42", "relevant_sources": ["base_manual.txt"]},
        {"query": "MIL-STD-810", "relevant_sources": ["avionics_spec.pdf"]},
        {"query": "Explain thermal runaway mitigation barriers", "relevant_sources": ["thermal_report.pdf"]},
        {"query": "Explain how MIL-STD-810 applies to vibration", "relevant_sources": ["avionics_spec.pdf"]},
    ]
    report = service.compare_retrieval_modes(eval_set, top_k=3)

    assert report["modes"] == ["legacy_rrf", "fixed", "adaptive"]
    assert report["query_count"] == 4
    for mode in ("legacy_rrf", "fixed", "adaptive"):
        metrics = report["summary"][mode]
        assert 0.0 <= metrics["retrieval_hit_rate"] <= 1.0
        assert 0.0 <= metrics["precision_at_k"] <= 1.0
        assert 0.0 <= metrics["recall_at_k"] <= 1.0
        assert 0.0 <= metrics["mean_reciprocal_rank"] <= 1.0
        assert metrics["average_retrieval_latency_ms"] >= 0.0

    assert {"fixed_vs_legacy_rrf", "adaptive_vs_legacy_rrf", "adaptive_vs_fixed"} == set(report["deltas"].keys())
    assert len(report["per_query"]) == 4
    for entry in report["per_query"]:
        assert set(entry["modes"].keys()) == {"legacy_rrf", "fixed", "adaptive"}
        assert set(entry["deltas"].keys()) == {"fixed_vs_legacy_rrf", "adaptive_vs_legacy_rrf", "adaptive_vs_fixed"}


def test_api_retrieve_endpoint_supports_mode_override_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_config(tmp_path)
    (config.project_root / "static").mkdir(parents=True, exist_ok=True)
    service = RAGService(config)
    monkeypatch.setattr(api_module, "load_config", lambda: config)
    monkeypatch.setattr(api_module, "build_service", lambda: service)

    client = TestClient(api_module.create_app())

    for mode in ("legacy_rrf", "fixed", "adaptive"):
        resp = client.post("/api/retrieve", json={"question": "MIL-STD-810", "top_k": 3, "retrieval_mode": mode})
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["retrieval_mode"] == mode
        assert payload["chunks"]
        first = payload["chunks"][0]
        for key in (
            "chunk_id",
            "document_id",
            "source",
            "page_number",
            "text",
            "score",
            "fused_score",
            "dense_score",
            "bm25_score",
            "normalized_dense_score",
            "normalized_bm25_score",
            "dense_weight",
            "bm25_weight",
            "query_type",
            "retrieval_mode",
            "reranker_score",
        ):
            assert key in first

    bad_resp = client.post("/api/retrieve", json={"question": "MIL-STD-810", "top_k": 3, "retrieval_mode": "unknown"})
    assert bad_resp.status_code == 422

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

import api as api_module
from config import AppConfig
from models import ChunkRecord
from query_decomposition import decompose_query, merge_subquery_evidence
from rag_service import RAGService
from verification import extract_claims, validate_citations, verify_answer


def _make_chunk(chunk_id: str, doc_id: str, source: str, text: str, page: int = 1) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        document_id=doc_id,
        source_filename=source,
        source_path=f"/tmp/{source}",
        source_type="pdf-extracted",
        text=text,
        page_number=page,
        chunk_index=1,
        metadata={"is_uploaded": True, "page_number": page},
    )


def _make_config(tmp_path: Path, vector_store: str = "numpy") -> AppConfig:
    raw_dir = tmp_path / "raw"
    uploaded_raw_dir = tmp_path / "uploaded_raw"
    uploads_dir = tmp_path / "uploads"
    processed_dir = tmp_path / "processed"
    index_dir = tmp_path / "index"
    reports_dir = tmp_path / "reports"
    for directory in (raw_dir, uploaded_raw_dir, uploads_dir, processed_dir, index_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)

    (raw_dir / "base_manual.txt").write_text(
        "Actuator response lag review checks command signals against deflection timing.",
        encoding="utf-8",
    )
    (uploaded_raw_dir / "vibration_spec.json").write_text(
        json.dumps(
            {
                "source_filename": "vibration_spec.pdf",
                "source_path": str(uploads_dir / "vibration_spec.pdf"),
                "pages": [
                    {
                        "page_number": 2,
                        "text": "MIL-STD-810 vibration testing procedure applies to avionics chassis mounts at 1200 Hz.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (uploaded_raw_dir / "battery_safety.json").write_text(
        json.dumps(
            {
                "source_filename": "battery_safety.pdf",
                "source_path": str(uploads_dir / "battery_safety.pdf"),
                "pages": [
                    {
                        "page_number": 4,
                        "text": "Thermal runaway mitigation deploys ceramic barriers above 80 degrees celsius.",
                    }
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
    )


def test_decompose_query_simple_and_complex_patterns() -> None:
    # Simple focused queries stay intact.
    simple = decompose_query("MIL-STD-810")
    assert simple.is_complex is False
    assert simple.subqueries == ["MIL-STD-810"]

    # Short noun phrases with "and" must not over-split.
    short_np = decompose_query("command and control")
    assert short_np.is_complex is False
    assert short_np.subqueries == ["command and control"]

    # Multiple explicit questions.
    multi_q = decompose_query("What is MIL-STD-810? How does thermal runaway mitigation work?")
    assert multi_q.is_complex is True
    assert multi_q.subqueries == ["What is MIL-STD-810?", "How does thermal runaway mitigation work?"]

    # Comparison query.
    comp = decompose_query("Compare turbulence-driven oscillation and controller instability")
    assert comp.is_complex is True
    assert len(comp.subqueries) == 2

    # Semicolon and numbered lists.
    semi = decompose_query("vibration testing requirements; thermal runaway barriers")
    assert semi.is_complex is True
    assert semi.subqueries == ["vibration testing requirements", "thermal runaway barriers"]

    numbered = decompose_query("1) check actuator lag 2) verify ceramic barrier rating 3) inspect telemetry")
    assert numbered.is_complex is True
    assert len(numbered.subqueries) == 3

    # Max subqueries cap.
    capped = decompose_query("1) alpha check 2) beta check 3) gamma check 4) delta check", max_subqueries=2)
    assert len(capped.subqueries) == 2

    # Empty query handled safely.
    empty = decompose_query("   ")
    assert empty.is_complex is False
    assert empty.subqueries == []


def test_merge_subquery_evidence_preserves_metadata_and_coverage() -> None:
    c1 = _make_chunk("vib-1", "vib", "vibration_spec.pdf", "MIL-STD-810 vibration mounts", page=2)
    c2 = _make_chunk("bat-1", "bat", "battery_safety.pdf", "Thermal runaway ceramic barriers", page=4)
    c3 = _make_chunk("vib-2", "vib", "vibration_spec.pdf", "Additional vibration fixture notes", page=3)

    merged = merge_subquery_evidence(
        [
            (
                "vibration testing",
                [
                    {"chunk": c1, "fused_score": 0.9, "dense_score": 0.8, "bm25_score": 4.0},
                    {"chunk": c3, "fused_score": 0.85, "dense_score": 0.7, "bm25_score": 3.0},
                ],
            ),
            (
                "thermal runaway",
                [
                    {"chunk": c2, "fused_score": 0.6, "dense_score": 0.6, "bm25_score": 2.0},
                    {"chunk": c1, "fused_score": 0.4, "dense_score": 0.4, "bm25_score": 1.0},
                ],
            ),
        ],
        top_k=2,
    )

    # Round-robin reservation guarantees both c1 (subquery 1 #1) and c2 (subquery 2 #1) appear.
    assert [item["chunk"].chunk_id for item in merged] == ["vib-1", "bat-1"]
    assert merged[0]["chunk"].source_filename == "vibration_spec.pdf"
    assert merged[0]["chunk"].page_number == 2
    assert merged[0]["matched_subqueries"] == ["vibration testing", "thermal runaway"]
    assert merged[0]["subquery_coverage"] == pytest.approx(1.0)
    assert merged[1]["chunk"].source_filename == "battery_safety.pdf"
    assert merged[1]["chunk"].page_number == 4
    assert merged[1]["subquery_coverage"] == pytest.approx(0.5)


def test_verify_answer_supported_partial_and_unsupported_claims() -> None:
    chunks = [
        _make_chunk(
            "vib-1",
            "vib",
            "vibration_spec.pdf",
            "MIL-STD-810 vibration testing procedure applies to avionics chassis mounts at 1200 Hz.",
            page=2,
        ),
        _make_chunk(
            "bat-1",
            "bat",
            "battery_safety.pdf",
            "Thermal runaway mitigation deploys ceramic barriers above 80 degrees celsius.",
            page=4,
        ),
    ]

    # Supported grounded answer.
    supported_answer = (
        "MIL-STD-810 vibration testing procedure applies to avionics chassis mounts at 1200 Hz [1]. "
        "Thermal runaway mitigation deploys ceramic barriers above 80 degrees celsius [2]."
    )
    ok = verify_answer(supported_answer, chunks)
    assert ok.is_grounded is True
    assert ok.insufficient_evidence is False
    assert ok.warning is None
    assert ok.supported_claim_count == 2
    assert ok.unsupported_claim_count == 0
    assert ok.support_ratio == pytest.approx(1.0)
    assert ok.citation_validation["all_citations_valid"] is True

    # Unsupported hallucinated claim + warning.
    hallucinated_answer = (
        "MIL-STD-810 vibration testing applies to avionics chassis mounts at 1200 Hz [1]. "
        "Quantum warp drives bypass atmospheric drag during lunar orbits [2]."
    )
    bad = verify_answer(hallucinated_answer, chunks)
    assert bad.is_grounded is False
    assert bad.insufficient_evidence is True
    assert bad.unsupported_claim_count == 1
    assert bad.warning is not None
    assert bad.claims[1]["status"] == "unsupported"

    # Fabricated code/number caught even when wording overlaps heavily.
    fabricated_num = "MIL-STD-999 vibration testing procedure applies to avionics chassis mounts at 950 Hz [1]."
    num_res = verify_answer(fabricated_num, chunks)
    assert num_res.is_grounded is False
    assert num_res.claims[0]["status"] != "supported"
    assert "950" in num_res.claims[0]["unmatched_numbers_or_codes"]
    assert "mil-std-999" in num_res.claims[0]["unmatched_numbers_or_codes"]

    # Empty retrieved evidence triggers insufficient-evidence warning.
    empty_res = verify_answer("Some answer [1].", [])
    assert empty_res.is_grounded is False
    assert empty_res.insufficient_evidence is True
    assert empty_res.warning is not None

    # Refusal-only answer does not miscount refusal as a hallucination.
    refusal = verify_answer("I could not find evidence in the indexed corpus to answer that question.", chunks)
    assert refusal.insufficient_evidence is True
    assert refusal.unsupported_claim_count == 0
    assert refusal.warning is not None


def test_citation_validation_invalid_unfaithful_and_uncited() -> None:
    chunks = [
        _make_chunk("vib-1", "vib", "vibration_spec.pdf", "MIL-STD-810 vibration testing applies to chassis mounts.", page=2),
        _make_chunk("bat-1", "bat", "battery_safety.pdf", "Thermal runaway mitigation deploys ceramic barriers.", page=4),
        _make_chunk("man-1", "man", "base_manual.txt", "Actuator deflection timing checks command signals.", page=1),
    ]

    # Out-of-range citation [9] and [0]
    cv = validate_citations("MIL-STD-810 testing [1] and extra claim [9] and zero [0].", chunks)
    assert cv.all_citations_valid is False
    assert cv.valid_citations == [1]
    assert cv.invalid_citations == [9, 0]
    assert cv.uncited_retrieved_indices == [2, 3]
    assert cv.citation_details[0]["chunk_id"] == "vib-1"
    assert cv.citation_details[0]["source"] == "vibration_spec.pdf"
    assert cv.citation_details[0]["page_number"] == 2
    assert cv.citation_details[1]["valid"] is False

    # In-range citation [1] pointing at the wrong chunk for a claim supported by [2]
    unfaithful = verify_answer("Thermal runaway mitigation deploys ceramic barriers [1].", chunks)
    assert unfaithful.is_grounded is False
    assert unfaithful.claims[0]["citation_supported"] is False
    assert unfaithful.warning is not None
    assert "vib-1" not in unfaithful.claims[0]["supporting_chunk_ids"]
    assert "bat-1" in unfaithful.claims[0]["supporting_chunk_ids"]

    # Claim splitting preserves decimals and filenames.
    claims = extract_claims("See manual.txt for threshold 0.75. Actuator lag is reviewed [1].")
    assert len(claims) == 2


@pytest.mark.parametrize(
    "vector_backend",
    ["numpy"] + (["faiss"] if importlib.util.find_spec("faiss") is not None else []),
)
def test_ask_and_api_integrate_decomposition_verification_and_citations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vector_backend: str
) -> None:
    if vector_backend == "faiss" and importlib.util.find_spec("torch") is not None:
        import torch  # noqa: F401

    config = _make_config(tmp_path, vector_store=vector_backend)
    (config.project_root / "static").mkdir(parents=True, exist_ok=True)
    service = RAGService(config)
    monkeypatch.setattr(api_module, "load_config", lambda: config)
    monkeypatch.setattr(api_module, "build_service", lambda: service)

    question = "What is MIL-STD-810 vibration testing? How does thermal runaway mitigation work?"
    result = service.ask(question, top_k=3, retrieval_mode="adaptive")

    assert result["query_decomposition"]["is_complex"] is True
    assert len(result["subqueries"]) == 2
    assert result["verification"] is not None
    assert result["citation_validation"]["all_citations_valid"] is True
    assert result["verification"]["supported_claim_count"] >= 1
    assert isinstance(result["insufficient_evidence"], bool)

    sources = {c["source"] for c in result["retrieved_chunks"]}
    assert "vibration_spec.pdf" in sources
    assert "battery_safety.pdf" in sources
    assert all("matched_subqueries" in c and "subquery_coverage" in c for c in result["retrieved_chunks"])

    # API /api/ask, /api/retrieve, and /api/ask-stream preserve existing keys + include new metadata.
    client = TestClient(api_module.create_app())

    ask_resp = client.post("/api/ask", json={"question": question, "top_k": 3, "retrieval_mode": "adaptive"})
    assert ask_resp.status_code == 200
    ask_payload = ask_resp.json()
    for key in ("answer", "citations", "retrieved_chunks", "subqueries", "query_decomposition", "verification", "insufficient_evidence", "warning", "citation_validation"):
        assert key in ask_payload

    # Disabling decomposition works per request.
    no_decomp_resp = client.post(
        "/api/retrieve",
        json={"question": question, "top_k": 3, "enable_decomposition": False},
    )
    assert no_decomp_resp.status_code == 200
    assert no_decomp_resp.json()["query_decomposition"]["is_complex"] is False
    assert no_decomp_resp.json()["subqueries"] == [question]

    with client.stream("POST", "/api/ask-stream", json={"question": question, "top_k": 3}) as stream_resp:
        body = "".join(stream_resp.iter_text())
    assert stream_resp.status_code == 200
    assert "event: metadata" in body
    assert "query_decomposition" in body
    assert "event: done" in body
    assert '"verification"' in body
    assert '"citation_validation"' in body

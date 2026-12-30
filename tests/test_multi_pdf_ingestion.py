from __future__ import annotations

from pathlib import Path
import importlib.util
import json
import sys

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import api as api_module
from config import AppConfig
from rag_service import RAGService


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_pdf_bytes(pages: list[str]) -> bytes:
    """Create a valid minimal multi-page PDF with extractable text using pure Python."""

    objects: list[bytes] = []

    def add_object(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_object(b"")  # placeholder
    pages_id = add_object(b"")  # placeholder
    font_id = add_object(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for page_text in pages:
        escaped = _escape_pdf_text(page_text)
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        content_id = add_object(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )
        page_id = add_object(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")

    buffer = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj_id, body in enumerate(objects, start=1):
        offsets.append(len(buffer))
        buffer.extend(f"{obj_id} 0 obj\n".encode("ascii"))
        buffer.extend(body)
        buffer.extend(b"\nendobj\n")

    xref_offset = len(buffer)
    buffer.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buffer.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        buffer.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    buffer.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(buffer)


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
        "Actuator hydraulic baseline manual covers pressure relief thresholds and yaw damper damping.",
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
        chunk_size=180,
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
        max_conversation_turns=4,
        max_context_chunks=5,
        log_level="INFO",
    )


def test_multi_pdf_upload_preserves_base_docs_metadata_and_unique_ids(tmp_path: Path) -> None:
    service = RAGService(_make_config(tmp_path))

    pdf_alpha = _build_pdf_bytes(
        [
            "Turbine blade thermal barrier coating prevents oxidation during cruise.",
            "Thermal fatigue inspections occur every twelve hundred flight cycles.",
        ]
    )
    pdf_beta = _build_pdf_bytes(
        [
            "Cryogenic propellant boiloff valve maintains tank ullage pressure.",
            "Telemetry bus redundancy uses dual CAN channels for fault tolerance.",
        ]
    )

    result = service.upload_documents([("alpha_guide.pdf", pdf_alpha), ("beta_spec.pdf", pdf_beta)])

    assert len(result["uploaded"]) == 2
    assert result["skipped_duplicates"] == []

    docs_by_name = {doc["source_filename"]: doc for doc in service.list_documents()}
    assert {"base_manual.txt", "alpha_guide.pdf", "beta_spec.pdf"} == set(docs_by_name.keys())
    assert docs_by_name["alpha_guide.pdf"]["page_count"] == 2
    assert docs_by_name["beta_spec.pdf"]["page_count"] == 2
    assert docs_by_name["alpha_guide.pdf"]["is_uploaded"] is True
    assert docs_by_name["base_manual.txt"]["is_uploaded"] is False

    chunk_ids = [chunk.chunk_id for chunk in service.chunk_records]
    assert len(chunk_ids) == len(set(chunk_ids))

    alpha_chunks = [c for c in service.chunk_records if c.source_filename == "alpha_guide.pdf"]
    beta_chunks = [c for c in service.chunk_records if c.source_filename == "beta_spec.pdf"]
    assert [c.page_number for c in alpha_chunks] == [1, 2]
    assert [c.page_number for c in beta_chunks] == [1, 2]
    assert {c.document_id for c in alpha_chunks} == {"alpha_guide"}
    assert {c.document_id for c in beta_chunks} == {"beta_spec"}


def test_subsequent_single_and_multi_uploads_append_instead_of_replacing(tmp_path: Path) -> None:
    service = RAGService(_make_config(tmp_path))

    first = _build_pdf_bytes(["Avionics cooling loop circulates dielectric coolant."])
    second = _build_pdf_bytes(["Landing gear oleo strut nitrogen charge specification."])
    third = _build_pdf_bytes(["Composite wing spar ultrasonic delamination check."])

    r1 = service.upload_documents([("first.pdf", first)])
    assert [item["filename"] for item in r1["uploaded"]] == ["first.pdf"]

    r2 = service.upload_documents([("second.pdf", second), ("third.pdf", third)])
    assert [item["filename"] for item in r2["uploaded"]] == ["second.pdf", "third.pdf"]

    sources = {doc["source_filename"] for doc in service.list_documents()}
    assert sources == {"base_manual.txt", "first.pdf", "second.pdf", "third.pdf"}


def test_duplicate_detection_within_batch_and_across_uploads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = RAGService(_make_config(tmp_path))

    pdf_one = _build_pdf_bytes(["Unique rotor balancing procedure document alpha."])
    pdf_two = _build_pdf_bytes(["Unique stator winding insulation resistance beta."])

    first_batch = service.upload_documents(
        [("doc_one.pdf", pdf_one), ("doc_one_copy.pdf", pdf_one), ("doc_two.pdf", pdf_two)]
    )
    assert [item["filename"] for item in first_batch["uploaded"]] == ["doc_one.pdf", "doc_two.pdf"]
    assert first_batch["skipped_duplicates"] == ["doc_one_copy.pdf"]

    rebuild_calls = 0
    original_rebuild = service.rebuild_index

    def counting_rebuild():
        nonlocal rebuild_calls
        rebuild_calls += 1
        return original_rebuild()

    monkeypatch.setattr(service, "rebuild_index", counting_rebuild)

    duplicate_only = service.upload_documents([("doc_one.pdf", pdf_one), ("renamed_two.pdf", pdf_two)])
    assert duplicate_only["uploaded"] == []
    assert duplicate_only["skipped_duplicates"] == ["doc_one.pdf", "renamed_two.pdf"]
    assert rebuild_calls == 0

    sources = {doc["source_filename"] for doc in service.list_documents()}
    assert sources == {"base_manual.txt", "doc_one.pdf", "doc_two.pdf"}


def test_colliding_document_ids_and_exact_delete(tmp_path: Path) -> None:
    service = RAGService(_make_config(tmp_path))

    pdf_a = _build_pdf_bytes(["Version A content for report hyphen name."])
    pdf_b = _build_pdf_bytes(["Version B content for report underscore name."])
    pdf_c = _build_pdf_bytes(["Base manual name collision pdf content."])

    result = service.upload_documents([("my-doc.pdf", pdf_a), ("my_doc.pdf", pdf_b), ("base_manual.pdf", pdf_c)])
    ids = [item["document_id"] for item in result["uploaded"]]
    assert len(ids) == len(set(ids))
    assert "base_manual" not in ids  # must not collide with data/raw/base_manual.txt

    doc_a_id, doc_b_id = ids[0], ids[1]
    assert doc_a_id == "my_doc"
    assert doc_b_id == "my_doc_2"

    # Also check prefix collision safety during deletion: deleting `my_doc` must not delete `my_doc_2`.
    delete_result = service.delete_document(doc_a_id)
    assert delete_result["deleted"] is True

    remaining_ids = {doc["document_id"] for doc in service.list_documents()}
    assert doc_a_id not in remaining_ids
    assert doc_b_id in remaining_ids
    assert "base_manual" in remaining_ids

    # Deleting a non-existent document should not falsely report deletion.
    assert service.delete_document("does_not_exist")["deleted"] is False


def test_corrupt_pdf_in_batch_preserves_existing_index_and_documents(tmp_path: Path) -> None:
    service = RAGService(_make_config(tmp_path))

    valid_pdf = _build_pdf_bytes(["Existing valid hydraulic accumulator manual."])
    service.upload_documents([("valid.pdf", valid_pdf)])

    before_sources = {doc["source_filename"] for doc in service.list_documents()}
    before_chunks = len(service.chunk_records)

    new_valid = _build_pdf_bytes(["New valid flight data recorder spec."])
    corrupt_pdf = b"%PDF-1.4\nnot-a-valid-pdf-stream"

    with pytest.raises(RuntimeError, match="corrupt.pdf"):
        service.upload_documents([("new_valid.pdf", new_valid), ("corrupt.pdf", corrupt_pdf)])

    after_sources = {doc["source_filename"] for doc in service.list_documents()}
    assert after_sources == before_sources
    assert len(service.chunk_records) == before_chunks
    assert not (service.config.uploads_dir / "new_valid.pdf").exists()
    assert not (service.config.uploaded_raw_dir / "new_valid.json").exists()


def test_list_documents_page_count_fallback_without_registry(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    payload = {
        "source_filename": "legacy_manual.pdf",
        "source_path": str(config.uploads_dir / "legacy_manual.pdf"),
        "pages": [
            {"page_number": 1, "text": "Intro page content."},
            {"page_number": 2, "text": "Middle page content."},
            {"page_number": 3, "text": "Final page content."},
        ],
    }
    (config.uploaded_raw_dir / "legacy_manual.json").write_text(json.dumps(payload), encoding="utf-8")

    service = RAGService(config)
    docs_by_name = {doc["source_filename"]: doc for doc in service.list_documents()}
    assert docs_by_name["legacy_manual.pdf"]["page_count"] == 3


@pytest.mark.parametrize(
    "vector_backend",
    ["numpy"] + (["faiss"] if importlib.util.find_spec("faiss") is not None else []),
)
def test_cross_document_hybrid_retrieval_bm25_and_vector_store(tmp_path: Path, vector_backend: str) -> None:
    service = RAGService(_make_config(tmp_path, vector_store=vector_backend))

    pdf_one = _build_pdf_bytes(
        [
            "Magnetosphere sensor calibration uses fluxgate offsets on orbit.",
            "Orbit inclination drift correction fires thruster pairs for two seconds.",
        ]
    )
    pdf_two = _build_pdf_bytes(
        [
            "Lithium sulfide electrolyte degrades rapidly above eighty degrees celsius.",
            "Thermal runaway mitigation deploys ceramic phase change barriers.",
        ]
    )

    service.upload_documents([("magnetosphere.pdf", pdf_one), ("battery_safety.pdf", pdf_two)])
    assert service.vector_store.backend_name == vector_backend

    # Combined query spanning terms from both PDFs + base TXT should retrieve chunks across multiple sources.
    results = service.retrieve_with_metadata(
        "magnetosphere fluxgate calibration and lithium sulfide thermal runaway and yaw damper",
        top_k=5,
    )
    retrieved_sources = {item["chunk"].source_filename for item in results}
    assert "magnetosphere.pdf" in retrieved_sources
    assert "battery_safety.pdf" in retrieved_sources
    assert any(item["bm25_score"] > 0 for item in results)
    assert any(item["dense_score"] > 0 for item in results)

    # Confirm page numbers and document IDs are preserved on retrieved chunks.
    for item in results:
        chunk = item["chunk"]
        if chunk.source_filename in {"magnetosphere.pdf", "battery_safety.pdf"}:
            assert chunk.page_number in {1, 2}
            assert chunk.chunk_id.startswith(f"{chunk.document_id}-")


def test_fastapi_upload_endpoint_multi_single_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _make_config(tmp_path)
    (config.project_root / "static").mkdir(parents=True, exist_ok=True)
    service = RAGService(config)
    monkeypatch.setattr(api_module, "load_config", lambda: config)
    monkeypatch.setattr(api_module, "build_service", lambda: service)

    client = TestClient(api_module.create_app())

    pdf_one = _build_pdf_bytes(["Servo actuator backlash tolerance specification."])
    pdf_two = _build_pdf_bytes(["Pitot tube anti-icing heater wattage requirements."])
    pdf_three = _build_pdf_bytes(["Weather radar radome attenuation limits."])

    # Single-PDF upload still works
    single_resp = client.post(
        "/api/upload-documents",
        files=[("files", ("servo.pdf", pdf_one, "application/pdf"))],
    )
    assert single_resp.status_code == 200
    assert [u["filename"] for u in single_resp.json()["uploaded"]] == ["servo.pdf"]

    # Multi-PDF upload preserves previous PDF and skips duplicate
    multi_resp = client.post(
        "/api/upload-documents",
        files=[
            ("files", ("pitot.pdf", pdf_two, "application/pdf")),
            ("files", ("radome.pdf", pdf_three, "application/pdf")),
            ("files", ("servo_dup.pdf", pdf_one, "application/pdf")),
        ],
    )
    assert multi_resp.status_code == 200
    multi_payload = multi_resp.json()
    assert [u["filename"] for u in multi_payload["uploaded"]] == ["pitot.pdf", "radome.pdf"]
    assert multi_payload["skipped_duplicates"] == ["servo_dup.pdf"]
    doc_names = {d["source_filename"] for d in multi_payload["documents"]}
    assert doc_names == {"base_manual.txt", "servo.pdf", "pitot.pdf", "radome.pdf"}

    # Non-PDF rejected with 400
    non_pdf_resp = client.post(
        "/api/upload-documents",
        files=[("files", ("notes.txt", b"hello", "text/plain"))],
    )
    assert non_pdf_resp.status_code == 400

    # Empty PDF rejected with 400
    empty_resp = client.post(
        "/api/upload-documents",
        files=[("files", ("empty.pdf", b"", "application/pdf"))],
    )
    assert empty_resp.status_code == 400

    # Corrupt PDF rejected with 422 while preserving existing documents
    corrupt_resp = client.post(
        "/api/upload-documents",
        files=[("files", ("bad.pdf", b"%PDF-broken", "application/pdf"))],
    )
    assert corrupt_resp.status_code == 422
    assert "bad.pdf" in corrupt_resp.json()["detail"]

    docs_resp = client.get("/api/documents")
    assert docs_resp.status_code == 200
    assert {d["source_filename"] for d in docs_resp.json()["documents"]} == doc_names

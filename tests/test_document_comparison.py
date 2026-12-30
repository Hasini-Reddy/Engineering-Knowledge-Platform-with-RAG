from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import types

from fastapi.testclient import TestClient
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import api as api_module
from config import AppConfig
from document_analysis import (
    COMPARISON_ASPECTS,
    JD_ASPECTS,
    NO_SIMILARITIES_MESSAGE,
    NOT_APPLICABLE_MESSAGE,
    NOT_SPECIFIED_MESSAGE,
    _clean_overlap_prefix,
    deduplicate_citations,
    detect_document_type,
    sanitize_prompt_text,
    _snippet,
)
from rag_service import RAGService
from verification import verify_answer
from models import ChunkRecord


def _make_config(tmp_path: Path, vector_store: str = "numpy", llm_provider: str = "extractive") -> AppConfig:
    raw_dir = tmp_path / "raw"
    uploaded_raw_dir = tmp_path / "uploaded_raw"
    uploads_dir = tmp_path / "uploads"
    processed_dir = tmp_path / "processed"
    index_dir = tmp_path / "index"
    reports_dir = tmp_path / "reports"
    for directory in (raw_dir, uploaded_raw_dir, uploads_dir, processed_dir, index_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)

    (raw_dir / "base_manual.txt").write_text(
        "Objective: provide baseline actuator lag inspection guidance. "
        "Methodology: compare command signals and deflection timing logs.",
        encoding="utf-8",
    )

    (uploaded_raw_dir / "paper_alpha.json").write_text(
        json.dumps(
            {
                "source_filename": "paper_alpha.pdf",
                "source_path": str(uploads_dir / "paper_alpha.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": "Our objective is to improve hybrid retrieval precision for engineering manuals.",
                    },
                    {
                        "page_number": 2,
                        "text": "Methodology uses BM25 and FAISS vector search inside a unified retrieval framework.",
                    },
                    {
                        "page_number": 3,
                        "text": "Evaluation results show improved recall and reduced latency on benchmark queries.",
                    },
                    {
                        "page_number": 4,
                        "text": "A key limitation is sensitivity to scanned PDFs without OCR preprocessing.",
                    },
                    {
                        "page_number": 5,
                        "text": "Conclusion: hybrid retrieval strengthens traceability for future technical assistants.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # paper_beta intentionally omits limitations and conclusions to verify missing-aspect honesty.
    (uploaded_raw_dir / "paper_beta.json").write_text(
        json.dumps(
            {
                "source_filename": "paper_beta.pdf",
                "source_path": str(uploads_dir / "paper_beta.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": "The goal of this study is reliable citation grounding for customs clearance assistants.",
                    },
                    {
                        "page_number": 2,
                        "text": "Our approach combines BM25 lexical matching with hypergraph visualization indexing.",
                    },
                    {
                        "page_number": 3,
                        "text": "Findings demonstrate accurate retrieval performance across structured tariff tables.",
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
        chunk_size=260,
        chunk_overlap=0,
        chunk_separators=["\n\n", "\n", ". ", " "],
        default_top_k=5,
        retrieval_candidate_pool=20,
        embedding_model_name="missing-local-model",
        enable_hybrid_retrieval=True,
        reranker_model_name="disabled-reranker",
        vector_store_preference=vector_store,
        enable_reranking=False,
        llm_provider=llm_provider,
        llm_model="gemma3:4b" if llm_provider == "ollama" else "local-extractive",
        openai_api_key="",
        openai_base_url="",
        ollama_base_url="http://localhost:11434",
        llm_temperature=0.0,
        max_context_chunks=5,
        max_conversation_turns=4,
        log_level="INFO",
    )


def test_summarize_document_preserves_metadata_and_handles_missing_aspects(tmp_path: Path) -> None:
    service = RAGService(_make_config(tmp_path))

    alpha = service.summarize_document("paper_alpha", top_k=6)
    assert alpha is not None
    assert alpha["document_id"] == "paper_alpha"
    assert alpha["source_filename"] == "paper_alpha.pdf"
    assert alpha["page_count"] == 5
    assert alpha["generation_mode"] == "extractive"
    assert alpha["citation_validation"]["all_citations_valid"] is True
    assert alpha["verification"]["is_grounded"] is True
    assert all(c["document_id"] == "paper_alpha" and c["source"] == "paper_alpha.pdf" for c in alpha["citations"])
    for aspect in COMPARISON_ASPECTS:
        assert alpha["aspects"][aspect]["found"] is True

    # paper_beta has NO limitations or conclusions cues — must not invent them.
    beta = service.summarize_document("paper_beta", top_k=6)
    assert beta is not None
    assert beta["aspects"]["objectives"]["found"] is True
    assert beta["aspects"]["methodologies"]["found"] is True
    assert beta["aspects"]["findings"]["found"] is True
    assert beta["aspects"]["limitations"]["found"] is False
    assert beta["aspects"]["limitations"]["summary"] == NOT_SPECIFIED_MESSAGE
    assert beta["aspects"]["conclusions"]["found"] is False
    assert beta["aspects"]["conclusions"]["summary"] == NOT_SPECIFIED_MESSAGE

    assert service.summarize_document("missing_doc") is None


@pytest.mark.parametrize(
    "vector_backend",
    ["numpy"] + (["faiss"] if importlib.util.find_spec("faiss") is not None else []),
)
def test_compare_documents_isolates_evidence_and_preserves_citations(
    tmp_path: Path, vector_backend: str
) -> None:
    if vector_backend == "faiss" and importlib.util.find_spec("torch") is not None:
        import torch  # noqa: F401

    service = RAGService(_make_config(tmp_path, vector_store=vector_backend))
    assert service.vector_store.backend_name == vector_backend

    result = service.compare_documents(["paper_alpha", "paper_beta"], top_k_per_doc=6)
    assert result["document_ids"] == ["paper_alpha", "paper_beta"]
    assert len(result["documents"]) == 2
    assert result["generation_mode"] == "extractive"
    assert result["citation_validation"]["all_citations_valid"] is True
    assert result["similarities"]
    assert result["differences"]

    matrix_by_aspect = {row["aspect"]: row for row in result["comparison_matrix"]}
    assert set(matrix_by_aspect.keys()) == set(COMPARISON_ASPECTS)

    # Evidence for each document must never leak chunks from the other document.
    for row in result["comparison_matrix"]:
        for doc_id in ("paper_alpha", "paper_beta"):
            entry = row["entries"][doc_id]
            for ev in entry["evidence"]:
                assert ev["document_id"] == doc_id
                assert ev["source"] == f"{doc_id}.pdf"
                assert ev["chunk_id"].startswith(f"{doc_id}-")
                assert ev["page_number"] is not None

    assert matrix_by_aspect["limitations"]["entries"]["paper_alpha"]["found"] is True
    assert matrix_by_aspect["limitations"]["entries"]["paper_beta"]["found"] is False
    assert matrix_by_aspect["limitations"]["entries"]["paper_beta"]["summary"] == NOT_SPECIFIED_MESSAGE
    assert matrix_by_aspect["conclusions"]["entries"]["paper_beta"]["found"] is False

    # Three-document comparison (2 PDFs + 1 base TXT) also works cleanly.
    three_way = service.compare_documents(["paper_alpha", "paper_beta", "base_manual"], top_k_per_doc=4)
    assert len(three_way["documents"]) == 3
    assert {c["document_id"] for c in three_way["citations"]} == {"paper_alpha", "paper_beta", "base_manual"}


def test_ollama_mode_and_fallback_and_unsupported_claim_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = RAGService(_make_config(tmp_path, llm_provider="ollama"))

    # Case 1: Ollama unavailable -> graceful extractive fallback.
    fake_fail = types.SimpleNamespace(
        generate=lambda model, prompt: (_ for _ in ()).throw(RuntimeError("ollama offline"))
    )
    monkeypatch.setitem(sys.modules, "ollama", fake_fail)
    fallback_res = service.summarize_document("paper_alpha", top_k=4)
    assert fallback_res is not None
    assert fallback_res["generation_mode"] == "extractive"
    assert fallback_res["citation_validation"]["all_citations_valid"] is True

    # Case 2: Ollama returns unsupported claim and invalid citation -> warning surfaced.
    fake_bad_ollama = types.SimpleNamespace(
        generate=lambda model, prompt: {
            "response": "Quantum warp reactors solved all thermal losses at 9999 kelvin [99]."
        }
    )
    monkeypatch.setitem(sys.modules, "ollama", fake_bad_ollama)
    bad_cmp = service.compare_documents(["paper_alpha", "paper_beta"], top_k_per_doc=4)
    assert bad_cmp["generation_mode"] == "ollama"
    assert bad_cmp["insufficient_evidence"] is True
    assert bad_cmp["verification"]["is_grounded"] is False
    assert bad_cmp["citation_validation"]["all_citations_valid"] is False
    assert bad_cmp["warning"] is not None


def test_fastapi_summarize_and_compare_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _make_config(tmp_path)
    (config.project_root / "static").mkdir(parents=True, exist_ok=True)
    service = RAGService(config)
    monkeypatch.setattr(api_module, "load_config", lambda: config)
    monkeypatch.setattr(api_module, "build_service", lambda: service)

    client = TestClient(api_module.create_app())

    # Summarize valid document.
    sum_resp = client.post("/api/summarize-document", json={"document_id": "paper_alpha", "top_k": 5})
    assert sum_resp.status_code == 200
    sum_payload = sum_resp.json()
    assert sum_payload["document_id"] == "paper_alpha"
    assert "verification" in sum_payload
    assert "citation_validation" in sum_payload

    # Summarize unknown document -> 404.
    assert client.post("/api/summarize-document", json={"document_id": "nonexistent"}).status_code == 404

    # Compare 2 valid documents -> 200.
    cmp_resp = client.post(
        "/api/compare-documents",
        json={"document_ids": ["paper_alpha", "paper_beta"], "focus_query": "retrieval precision"},
    )
    assert cmp_resp.status_code == 200
    cmp_payload = cmp_resp.json()
    assert cmp_payload["document_ids"] == ["paper_alpha", "paper_beta"]
    assert len(cmp_payload["comparison_matrix"]) == 5
    assert "similarities" in cmp_payload
    assert "differences" in cmp_payload
    assert "citations" in cmp_payload
    assert "verification" in cmp_payload

    # Duplicate-only document list -> 400.
    assert client.post("/api/compare-documents", json={"document_ids": ["paper_alpha", "paper_alpha"]}).status_code == 400
    # Fewer than 2 items -> 422.
    assert client.post("/api/compare-documents", json={"document_ids": ["paper_alpha"]}).status_code == 422
    # Missing document -> 404.
    assert client.post("/api/compare-documents", json={"document_ids": ["paper_alpha", "missing"]}).status_code == 404

    # Confirm existing endpoints still operate cleanly.
    assert client.get("/api/documents").status_code == 200
    assert client.post("/api/retrieve", json={"question": "BM25 FAISS", "top_k": 3}).status_code == 200


def test_unrelated_documents_reject_boilerplate_and_generic_similarities(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    (config.uploaded_raw_dir / "warehouse_jd.json").write_text(
        json.dumps(
            {
                "source_filename": "warehouse_jd.pdf",
                "source_path": str(config.uploads_dir / "warehouse_jd.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": "Amazon is an Equal Opportunity Employer. Basic qualifications include supporting OPEX targets and often working across shifts.",
                    },
                    {
                        "page_number": 2,
                        "text": "Without limitation, maintaining warehouse fulfilment documentation and coordinating vendor analysis for delivery schedules.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    service = RAGService(config)

    res = service.compare_documents(["warehouse_jd", "paper_alpha"], top_k_per_doc=6)
    assert res["similarities"] == [NO_SIMILARITIES_MESSAGE]
    assert res["citation_validation"]["all_citations_valid"] is True

    matrix = {row["aspect"]: row["entries"] for row in res["comparison_matrix"]}
    # Research aspects must be explicitly marked not_applicable for the job description.
    for aspect in COMPARISON_ASPECTS:
        assert matrix[aspect]["warehouse_jd"]["found"] is False
        assert matrix[aspect]["warehouse_jd"]["status"] == "not_applicable"
        assert NOT_APPLICABLE_MESSAGE in matrix[aspect]["warehouse_jd"]["summary"]
        for ev in matrix[aspect]["paper_alpha"]["evidence"]:
            assert ev["document_id"] == "paper_alpha"

    # Job description aspects must be explicitly marked not_applicable for the research paper.
    for aspect in JD_ASPECTS:
        assert matrix[aspect]["paper_alpha"]["found"] is False
        assert matrix[aspect]["paper_alpha"]["status"] == "not_applicable"
        assert NOT_APPLICABLE_MESSAGE in matrix[aspect]["paper_alpha"]["summary"]


def test_warning_distinguishes_citation_validity_from_evidence_support() -> None:
    chunks = [
        ChunkRecord(
            chunk_id="c1",
            document_id="doc1",
            source_filename="doc1.pdf",
            source_path="/tmp/doc1.pdf",
            source_type="pdf-extracted",
            text="BM25 retrieval and FAISS vector search improve recall on engineering manuals.",
            page_number=1,
            chunk_index=1,
            metadata={"is_uploaded": True, "page_number": 1},
        )
    ]

    # Valid citation index [1], but low lexical overlap with cited chunk -> clearly separated message.
    low_overlap = verify_answer("This paper proposes something else entirely regarding billing cycles [1].", chunks)
    assert low_overlap.citation_validation["all_citations_valid"] is True
    assert low_overlap.warning is not None
    assert "Evidence support" in low_overlap.warning
    assert "Citation validity issue" not in low_overlap.warning

    # Invalid citation index [7] -> explicit citation validity message.
    bad_cite = verify_answer("BM25 retrieval and FAISS vector search improve recall [7].", chunks)
    assert bad_cite.citation_validation["all_citations_valid"] is False
    assert bad_cite.warning is not None
    assert "Citation validity issue" in bad_cite.warning

    # Leading orphaned single-letter overlap fragment cleaned safely without harming real words.
    assert _clean_overlap_prefix("l studies investigate retrieval.") == "studies investigate retrieval."
    assert _clean_overlap_prefix("A retrieval pipeline works.") == "A retrieval pipeline works."
    assert _clean_overlap_prefix("I observed latency reduction.") == "I observed latency reduction."


def test_document_type_detection_and_citation_deduplication() -> None:
    def chunk(text: str, doc_id: str = "d") -> ChunkRecord:
        return ChunkRecord(
            chunk_id=f"{doc_id}-1",
            document_id=doc_id,
            source_filename=f"{doc_id}.pdf",
            source_path=f"/tmp/{doc_id}.pdf",
            source_type="pdf-extracted",
            text=text,
            page_number=1,
            chunk_index=1,
            metadata={"is_uploaded": True, "page_number": 1},
        )

    # Job description correctly classified.
    assert (
        detect_document_type(
            [chunk("Amazon is an Equal Opportunity Employer. Basic qualifications include bachelor's degree and work across shifts.")]
        )
        == "job_description"
    )
    # Research paper containing 'international' and 'internal' and 'apply' must NOT be classified as a job description.
    assert (
        detect_document_type(
            [
                chunk(
                    "Abstract: An international study on internal retrieval pipelines. "
                    "Methodology, experiment, evaluation, baseline, dataset, limitations, conclusion, references."
                )
            ]
        )
        == "research_paper"
    )
    # Technical manual without paper/JD signals stays technical_document.
    assert (
        detect_document_type([chunk("Actuator lag review checks hydraulic pressure and deflection timing logs.")])
        == "technical_document"
    )

    # Deduplication collapses adjacent identical markers and redundant trailing clusters only.
    assert deduplicate_citations("Claim one [1] [1].") == "Claim one [1]."
    assert deduplicate_citations("Claim one [1] and claim two [2]. [1] [2].") == "Claim one [1] and claim two [2]."
    # Unique trailing markers (including invalid markers!) MUST NOT be removed.
    assert deduplicate_citations("Claim one [1]. [2] [7].") == "Claim one [1]. [2] [7]."
    # Different paragraphs are scoped independently.
    assert (
        deduplicate_citations("First paragraph [1].\n\nSecond paragraph [2]. [2].")
        == "First paragraph [1].\n\nSecond paragraph [2]."
    )


def test_ollama_invalid_citations_7_8_13_remain_visible_and_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = RAGService(_make_config(tmp_path, llm_provider="ollama"))
    fake_ollama = types.SimpleNamespace(
        generate=lambda model, prompt: {
            "response": (
                "Objective improves hybrid retrieval [1] [1]. "
                "Extra claim cites out-of-range markers [7] [8] and [13]. [1] [7]"
            )
        }
    )
    monkeypatch.setitem(sys.modules, "ollama", fake_ollama)

    res = service.summarize_document("paper_alpha", top_k=6)
    assert res is not None
    assert res["generation_mode"] == "ollama"
    assert res["citation_scope"] == "document_summary"
    assert res["prompt_chunk_count"] == len(res["citations"])
    assert res["prompt_chunk_count"] <= 6
    assert res["citation_validation"]["all_citations_valid"] is False
    assert set(res["citation_validation"]["invalid_citations"]) == {7, 8, 13}

    # Invalid markers must remain visible in summary text (never silently replaced).
    assert "[7]" in res["summary"]
    assert "[8]" in res["summary"]
    assert "[13]" in res["summary"]
    # Adjacent duplicate [1] [1] was cleaned without losing [1].
    assert "[1] [1]" not in res["summary"]
    assert "[1]" in res["summary"]

    flagged_issues = {c["issue_type"] for c in res["verification"]["claims"]}
    assert "invalid_citation" in flagged_issues


def test_two_research_papers_and_generic_similarity_exclusion(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    (config.uploaded_raw_dir / "hints_paper.json").write_text(
        json.dumps(
            {
                "source_filename": "HINTs.pdf",
                "source_path": str(config.uploads_dir / "HINTs.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": "Abstract: Our objective is hypergraph sensemaking using embeddings and LLMs. This system processes information and prompt models with strong analysis and results.",
                    },
                    {
                        "page_number": 2,
                        "text": "Methodology: We build an evaluation pipeline and experiment dataset with clustering visualization and semantic embeddings.",
                    },
                    {
                        "page_number": 3,
                        "text": "Findings: Evaluation metrics achieved high accuracy and performance. Limitations include scalability constraints. Conclusion outlines future directions.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (config.uploaded_raw_dir / "icca_paper.json").write_text(
        json.dumps(
            {
                "source_filename": "ICCA_RAG.pdf",
                "source_path": str(config.uploads_dir / "ICCA_RAG.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": "Abstract: Our objective is customs clearance retrieval using embeddings and LLMs. This system processes information and prompt models with strong analysis and results.",
                    },
                    {
                        "page_number": 2,
                        "text": "Methodology: An evaluation architecture and experiment dataset using BM25 semantic retrieval and citation grounding.",
                    },
                    {
                        "page_number": 3,
                        "text": "Findings: Evaluation metrics achieved improved recall and performance. Limitations include OCR drawbacks. Conclusion proposes future directions.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    service = RAGService(config)

    s_hints = service.summarize_document("hints_paper", top_k=6)
    s_icca = service.summarize_document("icca_paper", top_k=6)
    assert s_hints is not None and s_hints["document_type"] == "research_paper"
    assert s_icca is not None and s_icca["document_type"] == "research_paper"
    assert s_hints["citation_scope"] == "document_summary"
    assert s_icca["citation_scope"] == "document_summary"

    cmp_res = service.compare_documents(["hints_paper", "icca_paper"], top_k_per_doc=6)
    assert cmp_res["citation_scope"] == "comparison_unified"
    assert cmp_res["prompt_chunk_count"] == len(cmp_res["citations"])
    sim_text = " ".join(cmp_res["similarities"]).lower()

    # Generic words must not appear as similarities.
    for generic in ("system", "information", "prompt", "models", "work", "analysis", "results"):
        assert generic not in sim_text
    # Domain-specific shared concepts are retained.
    assert "embeddings" in sim_text
    assert "llms" in sim_text


def test_filename_and_content_doc_type_and_prompt_sanitization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def chunk(text: str, source: str, doc_id: str = "d") -> ChunkRecord:
        return ChunkRecord(
            chunk_id=f"{doc_id}-1",
            document_id=doc_id,
            source_filename=source,
            source_path=f"/tmp/{source}",
            source_type="pdf-extracted",
            text=text,
            page_number=1,
            chunk_index=1,
            metadata={"is_uploaded": True, "page_number": 1},
        )

    assert (
        detect_document_type(
            [chunk("Amazon is an Equal Opportunity Employer. Basic qualifications: B.Tech.", "Facilities Coordinator Intern_JD.pdf")]
        )
        == "job_description"
    )
    assert (
        detect_document_type(
            [chunk("Abstract: Customs clearance retrieval using RAG. 10.1109/ACCESS.2025.3544408. References.", "ICCA-RAG_Intelligent_Customs_Clearance_Assistant_Using_Retrieval-Augmented_Generation_RAG.pdf")]
        )
        == "research_paper"
    )
    assert (
        detect_document_type(
            [chunk("Abstract: Hypergraph visualization and entity linking et al. References.", "HINTs_Sensemaking_on_Large_Collections_of_Documents_With_Hypergraph_Visualization_and_INTelligent_Agents.pdf")]
        )
        == "research_paper"
    )
    # Must NOT classify as job_description solely because 'intern' appears in filename/content.
    assert (
        detect_document_type(
            [chunk("Abstract: Intern-collected dataset evaluation, methodology, conclusion, references et al.", "intern_study_paper.pdf")]
        )
        == "research_paper"
    )
    # Technical notes mentioning words like evaluation/findings/conclusion remain technical_document.
    assert (
        detect_document_type(
            [chunk("Incident review notes cover findings, evaluation, and conclusion of pitch lag.", "incident_review_notes.txt")]
        )
        == "technical_document"
    )

    # Prompt sanitization removes IEEE running footer & inline bib markers while preserving normal numbers.
    raw = (
        "3) CONTEXT CONSTRUCTION\n"
        "Entity linking model [47] reduces inaccuracies [32, 33] from 0.876 to 0.914 at 1200 Hz in 2025.\n"
        "Digital Object Identifier 10.1109/ACCESS.2025.3544408\n"
        "VOLUME 13, 2025 39719"
    )
    sanitized = sanitize_prompt_text(raw)
    assert "39719" not in sanitized
    assert "[47]" not in sanitized
    assert "[32, 33]" not in sanitized
    assert "10.1109/ACCESS.2025.3544408" not in sanitized
    assert "3) CONTEXT CONSTRUCTION" in sanitized
    assert "0.876 to 0.914" in sanitized
    assert "1200 Hz" in sanitized
    assert "2025" in sanitized

    # Ollama prompt receives sanitized text; if Ollama still hallucinates [39719] or [47], they stay visible & flagged.
    captured_prompts: list[str] = []
    config = _make_config(tmp_path, llm_provider="ollama")
    (config.uploaded_raw_dir / "ieee_sample.json").write_text(
        json.dumps(
            {
                "source_filename": "ICCA-RAG_sample.pdf",
                "source_path": str(config.uploads_dir / "ICCA-RAG_sample.pdf"),
                "pages": [{"page_number": 1, "text": raw}],
            }
        ),
        encoding="utf-8",
    )
    service = RAGService(config)

    def fake_generate(model, prompt):
        captured_prompts.append(prompt)
        return {"response": "Entity linking improves accuracy [47] and recall [39719]."}

    monkeypatch.setitem(sys.modules, "ollama", types.SimpleNamespace(generate=fake_generate))
    res = service.summarize_document("ieee_sample", top_k=3)
    assert res is not None
    assert captured_prompts
    assert "39719" not in captured_prompts[0]
    assert "[47]" not in captured_prompts[0]
    assert "3) CONTEXT CONSTRUCTION" in captured_prompts[0]
    # Simulated Ollama invalid markers remain visible & flagged.
    assert "[47]" in res["summary"]
    assert "[39719]" in res["summary"]
    assert res["citation_validation"]["all_citations_valid"] is False
    assert set(res["citation_validation"]["invalid_citations"]) == {47, 39719}


def test_abstract_objective_priority_metadata_skip_and_conditional_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_config(tmp_path, llm_provider="ollama")
    (config.uploaded_raw_dir / "structured_paper.json").write_text(
        json.dumps(
            {
                "source_filename": "structured_paper.pdf",
                "source_path": str(config.uploads_dir / "structured_paper.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": "Received 4 January 2025, accepted 16 February 2025, date of publication 21 February 2025. Digital Object Identifier 10.1109/ACCESS.2025.3544408",
                    },
                    {
                        "page_number": 1,
                        "text": "ABSTRACT This paper proposes a document processing framework using semantic search, RAG, LLMs, and embeddings for legal customs clearance.",
                    },
                    {
                        "page_number": 2,
                        "text": "Methodology: architecture combines BM25 retrieval with FAISS vector search and experiment pipeline.",
                    },
                    {
                        "page_number": 3,
                        "text": "Findings: evaluation metrics achieved significant accuracy, precision, and recall improvements.",
                    },
                    {
                        "page_number": 4,
                        "text": "Limitations include OCR drawbacks and latency constraints under heavy load.",
                    },
                    {
                        "page_number": 5,
                        "text": "Conclusion: future directions will expand multilingual embeddings and retrieval.",
                    },
                    {
                        "page_number": 9,
                        "text": "3) CONTEXT CONSTRUCTION The primary objective of the prompt is formatting inputs inside the module.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (config.uploaded_raw_dir / "peer_paper.json").write_text(
        json.dumps(
            {
                "source_filename": "peer_paper.pdf",
                "source_path": str(config.uploads_dir / "peer_paper.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": "ABSTRACT We propose document processing with semantic search, RAG, LLMs, and embeddings for legal research exploration.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    captured_prompts: list[str] = []

    def fake_generate(model, prompt):
        captured_prompts.append(prompt)
        return {"response": "Document processing uses semantic search and RAG [1]."}

    monkeypatch.setitem(sys.modules, "ollama", types.SimpleNamespace(generate=fake_generate))
    service = RAGService(config)

    s = service.summarize_document("structured_paper", top_k=6)
    assert s is not None
    # IEEE publication metadata header must NOT be chosen as citation [1].
    assert "Received 4 January" not in s["summary"]
    assert "ABSTRACT" in s["aspects"]["objectives"]["evidence"][0]["text"]
    assert "prompt is formatting" not in s["aspects"]["objectives"]["evidence"][0]["text"]
    # All 5 aspects populated -> prompt must NOT instruct appending 'Not specified' boilerplate.
    assert captured_prompts
    assert "do NOT add 'Not specified in the retrieved evidence.' boilerplate" in captured_prompts[0]

    # When comparing two papers sharing technical concepts AND 'legal', report technical concepts and exclude 'legal'.
    cmp_res = service.compare_documents(["structured_paper", "peer_paper"], top_k_per_doc=6)
    assert cmp_res["citation_validation"]["all_citations_valid"] is True
    sim_text = " ".join(cmp_res["similarities"]).lower()
    assert "legal" not in sim_text
    assert "semantic search" in sim_text
    assert "document processing" in sim_text
    assert "rag" in sim_text
    assert "llms" in sim_text

    # peer_paper is missing aspects -> comparison prompt keeps 'Not specified' instruction for missing aspects.
    assert "If an applicable aspect is absent" in captured_prompts[-1]


def test_bio_filter_disjoint_diffs_snippet_cleanup_and_late_headings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Snippet cleanup rejoins hyphenated breaks, skips leading fragments, preserves original chunk text.
    raw_frag = "al\n\nsemantic pipeline for stor-\n\nage optimization. These innovations improve customs clearance efficiency."
    cleaned = _snippet(raw_frag, max_chars=240)
    assert cleaned.startswith("These innovations improve customs clearance efficiency.")
    assert "al semantic" not in cleaned

    hyphen = _snippet("Optimizing stor-\n\nage and ver-\nsatility across large collections.", max_chars=240)
    assert "storage" in hyphen
    assert "versatility" in hyphen

    # 2. Author bios/references excluded from conclusions; normal 'future research' discussion preserved.
    config = _make_config(tmp_path, llm_provider="ollama")
    (config.uploaded_raw_dir / "full_paper.json").write_text(
        json.dumps(
            {
                "source_filename": "full_paper.pdf",
                "source_path": str(config.uploads_dir / "full_paper.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": "ABSTRACT This paper proposes hybrid retrieval using RAG, semantic search, and embeddings for customs clearance.",
                    },
                    {
                        "page_number": 2,
                        "text": "Early introduction discusses challenges and limitations of legacy manual systems in trade workflows.",
                    },
                    {
                        "page_number": 8,
                        "text": "Methodology: architecture integrates BM25 and FAISS vector search with an evaluation pipeline.",
                    },
                    {
                        "page_number": 12,
                        "text": "Findings: evaluation metrics achieved higher accuracy, precision, and recall on customs queries.",
                    },
                    {
                        "page_number": 14,
                        "text": "Limitations. First, real-time performance requires further optimization. Second, accuracy heavily depends on retrieval quality. Future work may integrate acknowledgements of uncertainty.",
                    },
                    {
                        "page_number": 15,
                        "text": "VI. CONCLUSION Future research will focus on optimizing retrieval efficiency and multilingual embeddings.",
                    },
                    {
                        "page_number": 16,
                        "text": "PANPAN QI was born in Jiangsu, China, in 2001. She received the Bachelor of Engineering degree. Her research interest includes image processing.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (config.uploaded_raw_dir / "other_paper.json").write_text(
        json.dumps(
            {
                "source_filename": "other_paper.pdf",
                "source_path": str(config.uploads_dir / "other_paper.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": "ABSTRACT We propose hypergraph sensemaking using RAG, semantic search, and embeddings for interactive visualization.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (config.uploaded_raw_dir / "unrelated_jd.json").write_text(
        json.dumps(
            {
                "source_filename": "Facilities_JD.pdf",
                "source_path": str(config.uploads_dir / "Facilities_JD.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": "Amazon is an Equal Opportunity Employer. Basic qualifications include B.Tech degree and work across shifts.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    prompts: list[str] = []

    def fake_generate(model, prompt):
        prompts.append(prompt)
        return {"response": ""}  # force extractive fallback so we verify deterministic similarity/diff output

    monkeypatch.setitem(sys.modules, "ollama", types.SimpleNamespace(generate=fake_generate))
    service = RAGService(config)

    summary = service.summarize_document("full_paper", top_k=6)
    assert summary is not None
    # Bio chunk must NEVER appear in conclusions or summary citations.
    assert all("PANPAN QI" not in c["source"] for c in summary["citations"])
    assert "PANPAN QI" not in summary["summary"]
    assert "was born in" not in summary["aspects"]["conclusions"]["summary"].lower()
    # Explicit VI. CONCLUSION and Limitations. First... chunks preferred over page-2 intro.
    assert "VI. CONCLUSION" in summary["aspects"]["conclusions"]["evidence"][0]["text"]
    assert "requires further optimization" in summary["aspects"]["limitations"]["evidence"][0]["text"]
    # Stored chunk text remains unmodified.
    raw_stored = next(c.text for c in service.chunk_records if c.document_id == "full_paper" and "PANPAN QI" in c.text)
    assert "was born in" in raw_stored

    # Similarities and differences must be strictly mutually exclusive.
    cmp_papers = service.compare_documents(["full_paper", "other_paper"], top_k_per_doc=6)
    assert cmp_papers["citation_validation"]["all_citations_valid"] is True
    sim_line = cmp_papers["similarities"][0].lower()
    diff_text = " ".join(cmp_papers["differences"]).lower()
    for term in ("rag", "semantic", "search", "embeddings"):
        assert term in sim_line
        assert f" {term}," not in diff_text and f" {term} [" not in diff_text

    # Unrelated comparison prompt must forbid generic similarity claims in the introduction.
    cmp_unrel = service.compare_documents(["full_paper", "unrelated_jd"], top_k_per_doc=6)
    assert cmp_unrel["similarities"] == [NO_SIMILARITIES_MESSAGE]
    assert "Do NOT open by claiming the documents share general similarities" in prompts[-1]


def test_full_shared_set_exclusion_and_system_limitation_priority(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    # Create 2 papers sharing >6 priority domain concepts so `retrieval` falls outside the top-6 display cap,
    # plus `ieee`/`reported` noise and a strength vs real-limitation pair mimicking ICCA-RAG -116 vs -119.
    (config.uploaded_raw_dir / "sys_a.json").write_text(
        json.dumps(
            {
                "source_filename": "sys_a.pdf",
                "source_path": str(config.uploads_dir / "sys_a.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": "ABSTRACT Using semantic search, document processing, entity linking, knowledge graph, hybrid retrieval, vector search, RAG, LLMs, and embeddings. Reported by IEEE.",
                    },
                    {
                        "page_number": 14,
                        "text": "This underscores retrieval augmentation in addressing the limitations of resource-constrained models. VI. CONCLUSION This study proposed a customs assistant.",
                    },
                    {
                        "page_number": 14,
                        "text": "tations. First, the real-time performance of the retrieval module requires further optimization. Second, accuracy heavily depends on the quality of retrieved content.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (config.uploaded_raw_dir / "sys_b.json").write_text(
        json.dumps(
            {
                "source_filename": "sys_b.pdf",
                "source_path": str(config.uploads_dir / "sys_b.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": "ABSTRACT We apply semantic search, document processing, entity linking, knowledge graph, hybrid retrieval, vector search, RAG, LLMs, embeddings, and retrieval for hypergraph sensemaking. Reported by IEEE.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    service = RAGService(config)

    # Own-system limitation chunk (`requires further optimization`) must beat strength statement (`addressing the limitations`).
    summary_a = service.summarize_document("sys_a", top_k=6)
    assert summary_a is not None
    assert "requires further optimization" in summary_a["aspects"]["limitations"]["evidence"][0]["text"]
    assert "addressing the limitations" not in summary_a["aspects"]["limitations"]["evidence"][0]["text"]

    # `retrieval` is shared by both docs (even if outside top-6 displayed similarities) -> must NOT appear in differences.
    # Generic publication terms `ieee` and `reported` must also be excluded from differences.
    cmp_res = service.compare_documents(["sys_a", "sys_b"], top_k_per_doc=6)
    assert cmp_res["citation_validation"]["all_citations_valid"] is True
    diff_text = " ".join(cmp_res["differences"]).lower()
    for excluded in ("retrieval", "ieee", "reported"):
        assert f" {excluded}," not in diff_text
        assert f" {excluded} [" not in diff_text
        assert f": {excluded} " not in diff_text


def test_ollama_comparison_prompt_includes_full_shared_concepts_and_reconciles_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_config(tmp_path, llm_provider="ollama")
    (config.uploaded_raw_dir / "doc_one.json").write_text(
        json.dumps(
            {
                "source_filename": "doc_one.pdf",
                "source_path": str(config.uploads_dir / "doc_one.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": (
                            "ABSTRACT This paper studies semantic, embeddings, RAG, LLMs, vector, search, "
                            "BM25, summarization, hallucination, and Retrieval-Augmented-Generation for "
                            "hypergraph sensemaking visualizations."
                        ),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (config.uploaded_raw_dir / "doc_two.json").write_text(
        json.dumps(
            {
                "source_filename": "doc_two.pdf",
                "source_path": str(config.uploads_dir / "doc_two.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": (
                            "ABSTRACT We propose a customs clearance assistant using semantic, embeddings, "
                            "RAG, LLMs, vector, search, BM25, summarization, hallucination, and retrieval "
                            "for multimodal tariff processing."
                        ),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    prompts: list[str] = []

    def fake_ollama_deny(model: str, prompt: str) -> dict[str, str]:
        prompts.append(prompt)
        return {
            "response": (
                "### Similarities\n"
                "No meaningful content similarities were identified in the retrieved evidence.\n\n"
                "### Differences\n"
                "doc_one.pdf focuses on hypergraph sensemaking [1], while doc_two.pdf focuses on customs clearance [2]."
            )
        }

    monkeypatch.setitem(sys.modules, "ollama", types.SimpleNamespace(generate=fake_ollama_deny))
    service = RAGService(config)

    res = service.compare_documents(["doc_one", "doc_two"], top_k_per_doc=6)
    assert res["generation_mode"] == "ollama"
    assert res["citation_validation"]["all_citations_valid"] is True

    compare_prompt = prompts[-1]
    assert "Verified Shared Technical Concepts" in compare_prompt
    assert f"Do NOT write '{NO_SIMILARITIES_MESSAGE}'" in compare_prompt
    assert "Keep document-specific differences strictly separate" in compare_prompt
    # Verify concepts BOTH inside AND outside the top-6 display list appear with supporting citations.
    for concept in ("semantic", "embeddings", "RAG", "LLMs", "vector", "search", "BM25", "summarization", "hallucination", "retrieval"):
        assert f"- {concept}:" in compare_prompt
    assert "doc_one.pdf [" in compare_prompt
    assert "doc_two.pdf [" in compare_prompt
    # Distinct-terms block must exclude shared technical concepts.
    distinct_block = compare_prompt.split("Document-Specific Distinct Terms")[1].split("Retrieved Evidence:")[0].lower()
    for shared in ("retrieval", "semantic", "embeddings", "rag", "llms", "vector", "search", "bm25", "summarization", "hallucination"):
        assert f" {shared}," not in distinct_block
        assert f": {shared}" not in distinct_block
    # False denial from Ollama must be reconciled to agree with the verified extractive similarities.
    assert NO_SIMILARITIES_MESSAGE not in res["comparison_summary"]
    assert res["similarities"][0] in res["comparison_summary"]
    assert "hypergraph sensemaking" in res["comparison_summary"]
    assert "customs clearance" in res["comparison_summary"]


def test_ollama_comparison_preserves_no_similarity_for_unrelated_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_config(tmp_path, llm_provider="ollama")
    (config.uploaded_raw_dir / "research_doc.json").write_text(
        json.dumps(
            {
                "source_filename": "research_doc.pdf",
                "source_path": str(config.uploads_dir / "research_doc.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": (
                            "ABSTRACT We present hypergraph sensemaking with LLMs, embeddings, and "
                            "vector search for interactive corpus exploration. Methodology and references included."
                        ),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (config.uploaded_raw_dir / "coord_jd.json").write_text(
        json.dumps(
            {
                "source_filename": "Facilities Coordinator Intern_JD.pdf",
                "source_path": str(config.uploads_dir / "Facilities Coordinator Intern_JD.pdf"),
                "pages": [
                    {
                        "page_number": 1,
                        "text": (
                            "Amazon is an Equal Opportunity Employer. Basic qualifications include a bachelor's degree "
                            "and work across shifts. Responsibilities include maintaining warehouse logs and vendor orders."
                        ),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    prompts: list[str] = []

    def fake_ollama_unrelated(model: str, prompt: str) -> dict[str, str]:
        prompts.append(prompt)
        return {
            "response": (
                f"### Similarities\n{NO_SIMILARITIES_MESSAGE}\n\n"
                "### Differences\nresearch_doc.pdf is a research paper [1]; Facilities Coordinator Intern_JD.pdf is a job description [2]."
            )
        }

    monkeypatch.setitem(sys.modules, "ollama", types.SimpleNamespace(generate=fake_ollama_unrelated))
    service = RAGService(config)

    res = service.compare_documents(["research_doc", "coord_jd"], top_k_per_doc=6)
    assert res["generation_mode"] == "ollama"
    assert res["similarities"] == [NO_SIMILARITIES_MESSAGE]
    assert NO_SIMILARITIES_MESSAGE in res["comparison_summary"]
    assert res["citation_validation"]["all_citations_valid"] is True

    compare_prompt = prompts[-1]
    assert "Verified Shared Technical Concepts" not in compare_prompt
    assert f"state explicitly: '{NO_SIMILARITIES_MESSAGE}'" in compare_prompt
    assert "Do NOT open by claiming the documents share general similarities" in compare_prompt


def test_compare_documents_uses_ollama_when_available_and_logs_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    service = RAGService(_make_config(tmp_path, llm_provider="ollama"))
    calls: list[tuple[str, int]] = []

    def fake_ollama_ok(model: str, prompt: str) -> dict[str, str]:
        calls.append((model, len(prompt)))
        return {
            "response": (
                "### Similarities\n"
                "Both papers use BM25 and retrieval [1] [2].\n\n"
                "### Differences\n"
                "paper_alpha.pdf evaluates latency [3], while paper_beta.pdf targets customs clearance [2]."
            )
        }

    monkeypatch.setitem(sys.modules, "ollama", types.SimpleNamespace(generate=fake_ollama_ok))
    ok_res = service.compare_documents(["paper_alpha", "paper_beta"], top_k_per_doc=6)
    assert ok_res["generation_mode"] == "ollama"
    assert all(doc["generation_mode"] == "ollama" for doc in ok_res["documents"])
    assert len(calls) == 3  # 2 summaries + 1 comparison synthesis
    assert all(model == "gemma3:4b" for model, _ in calls)
    assert ok_res["citation_validation"]["all_citations_valid"] is True

    # Empty or None response -> logs warning and falls back to extractive mode (never returns literal "None").
    caplog.clear()
    monkeypatch.setitem(
        sys.modules,
        "ollama",
        types.SimpleNamespace(generate=lambda model, prompt: {"response": None}),
    )
    with caplog.at_level("WARNING"):
        none_res = service.compare_documents(["paper_alpha", "paper_beta"], top_k_per_doc=4)
    assert none_res["generation_mode"] == "extractive"
    assert none_res["comparison_summary"] != "None"
    assert any("empty response" in rec.message for rec in caplog.records)

    # Exception only on comparison call (both summaries succeed) -> summaries stay "ollama", comparison falls back.
    caplog.clear()
    call_idx = {"n": 0}

    def fake_compare_fail(model: str, prompt: str) -> dict[str, str]:
        call_idx["n"] += 1
        if call_idx["n"] <= 2:
            return {"response": "Summary grounded in retrieved evidence [1]."}
        raise RuntimeError("context length exceeded")

    monkeypatch.setitem(sys.modules, "ollama", types.SimpleNamespace(generate=fake_compare_fail))
    with caplog.at_level("WARNING"):
        partial_res = service.compare_documents(["paper_alpha", "paper_beta"], top_k_per_doc=4)
    assert [doc["generation_mode"] for doc in partial_res["documents"]] == ["ollama", "ollama"]
    assert partial_res["generation_mode"] == "extractive"
    assert any("context length exceeded" in rec.message for rec in caplog.records)


def test_large_comparison_prompt_compacts_headers_and_preserves_citations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_config(tmp_path, llm_provider="ollama")
    long_name_a = "Very_Long_Research_Paper_Title_One_For_Testing_Prompt_Compaction_Alpha.pdf"
    long_name_b = "Very_Long_Research_Paper_Title_Two_For_Testing_Prompt_Compaction_Beta.pdf"
    filler = " ".join(f"Technical evaluation sentence number {i} discusses embeddings and RAG." for i in range(18))
    (config.uploaded_raw_dir / "long_a.json").write_text(
        json.dumps(
            {
                "source_filename": long_name_a,
                "source_path": str(config.uploads_dir / long_name_a),
                "pages": [{"page_number": p, "text": f"Objective {p}: {filler}"} for p in range(1, 9)],
            }
        ),
        encoding="utf-8",
    )
    (config.uploaded_raw_dir / "long_b.json").write_text(
        json.dumps(
            {
                "source_filename": long_name_b,
                "source_path": str(config.uploads_dir / long_name_b),
                "pages": [{"page_number": p, "text": f"Methodology {p}: {filler}"} for p in range(1, 9)],
            }
        ),
        encoding="utf-8",
    )

    prompts: list[str] = []

    def capture(model: str, prompt: str) -> dict[str, str]:
        prompts.append(prompt)
        return {"response": "Grounded comparison acknowledging embeddings and RAG [1] [2]."}

    monkeypatch.setitem(sys.modules, "ollama", types.SimpleNamespace(generate=capture))
    service = RAGService(config)
    res = service.compare_documents(["long_a", "long_b"], top_k_per_doc=6)
    assert res["generation_mode"] == "ollama"
    compare_prompt = prompts[-1]
    assert f"D1={long_name_a}" in compare_prompt
    assert f"D2={long_name_b}" in compare_prompt
    assert "document_id=" not in compare_prompt
    # Every unified citation marker [1]..[N] must be present in the compacted prompt.
    for idx in range(1, res["prompt_chunk_count"] + 1):
        assert f"[{idx}] " in compare_prompt

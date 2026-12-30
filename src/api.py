from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import load_config
from rag_service import build_service


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int = Field(default=5, ge=1, le=20)
    use_legacy_tfidf: bool = False
    conversation_id: str | None = None
    retrieval_mode: Literal["legacy_rrf", "fixed", "adaptive"] | None = None
    enable_decomposition: bool | None = None


class RebuildRequest(BaseModel):
    force: bool = True


class SummarizeDocumentRequest(BaseModel):
    document_id: str = Field(..., min_length=1)
    top_k: int = Field(default=6, ge=1, le=15)
    focus_query: str | None = None


class CompareDocumentsRequest(BaseModel):
    document_ids: list[str] = Field(..., min_length=2)
    focus_query: str | None = None
    top_k_per_doc: int = Field(default=6, ge=1, le=12)


def create_app() -> FastAPI:
    config = load_config()
    service = build_service()
    app = FastAPI(
        title=config.app_name,
        version="2.0.0",
        description="Production-style RAG application for engineering knowledge retrieval and grounded QA.",
    )

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "app": config.app_name, "metrics": service.compute_runtime_metrics()}

    @app.get("/api/corpus")
    def corpus() -> dict:
        return service.corpus_stats()

    @app.get("/api/metrics")
    def metrics() -> dict:
        return service.compute_runtime_metrics()

    @app.get("/api/documents")
    def list_documents() -> dict:
        return {"documents": service.list_documents()}

    @app.get("/api/documents/{document_id}")
    def document_detail(document_id: str) -> dict:
        chunks = service.get_document_chunks(document_id)
        if not chunks:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"document_id": document_id, "chunks": chunks}

    @app.delete("/api/documents/{document_id}")
    def delete_document(document_id: str) -> dict:
        result = service.delete_document(document_id)
        if not result["deleted"]:
            raise HTTPException(status_code=404, detail="Uploaded document not found.")
        return result

    @app.post("/api/upload-documents")
    async def upload_documents(files: Annotated[list[UploadFile], File(...)]) -> dict:
        payloads: list[tuple[str, bytes]] = []
        for item in files:
            filename = Path(item.filename or "").name
            if not filename or not filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail="Only PDF uploads are supported.")
            content = await item.read()
            if not content:
                raise HTTPException(status_code=400, detail=f"Uploaded PDF '{filename}' is empty.")
            payloads.append((filename, content))
        if not payloads:
            raise HTTPException(status_code=400, detail="No files were uploaded.")
        try:
            return service.upload_documents(payloads)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/ask")
    def ask(request: AskRequest) -> dict:
        if request.use_legacy_tfidf:
            legacy = service.retrieve_legacy(request.question, top_k=request.top_k)
            return {
                "question": request.question,
                "mode": "legacy_tfidf",
                "retrieved_chunks": [
                    {
                        "chunk_id": chunk.chunk_id,
                        "document_id": chunk.document_id,
                        "source": chunk.source_filename,
                        "page_number": chunk.page_number,
                        "text": chunk.text,
                        "score": round(score, 4),
                    }
                    for chunk, score in legacy
                ],
                "answer": "Legacy TF-IDF mode returns retrieval results only. Use semantic mode for LLM-backed answers.",
                "citations": [],
            }
        return service.ask(
            request.question,
            top_k=request.top_k,
            conversation_id=request.conversation_id,
            retrieval_mode=request.retrieval_mode,
            enable_decomposition=request.enable_decomposition,
        )

    @app.post("/api/ask-stream")
    def ask_stream(request: AskRequest) -> StreamingResponse:
        if request.use_legacy_tfidf:
            raise HTTPException(status_code=400, detail="Streaming is only supported for semantic RAG mode.")

        metadata, token_stream = service.ask_stream(
            request.question,
            top_k=request.top_k,
            conversation_id=request.conversation_id,
            retrieval_mode=request.retrieval_mode,
            enable_decomposition=request.enable_decomposition,
        )

        chunk_lookup = {chunk.chunk_id: chunk for chunk in service.chunk_records}
        ordered_chunks = [
            chunk_lookup[item["chunk_id"]]
            for item in metadata["retrieved_chunks"]
            if item["chunk_id"] in chunk_lookup
        ]

        def event_stream():
            answer_parts: list[str] = []
            yield f"event: metadata\ndata: {json.dumps(metadata)}\n\n"
            for delta in token_stream:
                answer_parts.append(delta)
                yield f"event: delta\ndata: {json.dumps({'delta': delta})}\n\n"

            full_answer = "".join(answer_parts).strip()
            verification = (
                service.verify_answer(full_answer, ordered_chunks)
                if service.config.enable_answer_verification
                else None
            )
            updated = service.conversations.append_turn(
                metadata["conversation_id"],
                question=request.question,
                answer=full_answer,
                citations=metadata["citations"],
            )
            done_payload = {
                "answer": full_answer,
                "conversation_summary": updated.summary,
                "conversation_turns": [turn.to_dict() for turn in updated.turns],
                "verification": verification,
                "insufficient_evidence": verification["insufficient_evidence"] if verification else False,
                "warning": verification["warning"] if verification else None,
                "citation_validation": verification["citation_validation"] if verification else None,
            }
            yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/api/retrieve")
    def retrieve(request: AskRequest) -> dict:
        items, decomposition = service.retrieve_with_decomposition(
            request.question,
            top_k=request.top_k,
            conversation_context=service.conversations.build_context(request.conversation_id),
            retrieval_mode=request.retrieval_mode,
            enable_decomposition=request.enable_decomposition,
        )
        return {
            "question": request.question,
            "retrieval_mode": items[0].get("retrieval_mode") if items else service._resolve_retrieval_mode(request.retrieval_mode),
            "query_type": items[0].get("query_type") if items else None,
            "subqueries": decomposition["subqueries"],
            "query_decomposition": decomposition,
            "chunks": [
                {
                    "chunk_id": item["chunk"].chunk_id,
                    "document_id": item["chunk"].document_id,
                    "source": item["chunk"].source_filename,
                    "page_number": item["chunk"].page_number,
                    "text": item["chunk"].text,
                    "score": round(float(item.get("reranker_score", item.get("fused_score", 0.0))), 4),
                    "fused_score": round(float(item.get("fused_score", 0.0)), 4),
                    "dense_score": round(float(item.get("dense_score", 0.0)), 4),
                    "bm25_score": round(float(item.get("bm25_score", 0.0)), 4),
                    "normalized_dense_score": service._round_optional(item.get("normalized_dense_score")),
                    "normalized_bm25_score": service._round_optional(item.get("normalized_bm25_score")),
                    "dense_weight": service._round_optional(item.get("dense_weight")),
                    "bm25_weight": service._round_optional(item.get("bm25_weight")),
                    "query_type": item.get("query_type"),
                    "retrieval_mode": item.get("retrieval_mode"),
                    "matched_subqueries": item.get("matched_subqueries", [request.question]),
                    "subquery_coverage": item.get("subquery_coverage", 1.0),
                    "reranker_score": round(float(item.get("reranker_score", item.get("fused_score", 0.0))), 4),
                }
                for item in items
            ],
        }

    @app.get("/api/conversations/{conversation_id}")
    def conversation_detail(conversation_id: str) -> dict:
        payload = service.get_conversation(conversation_id)
        if payload is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return payload

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation(conversation_id: str) -> dict:
        deleted = service.delete_conversation(conversation_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return {"deleted": True, "conversation_id": conversation_id}

    @app.post("/api/summarize-document")
    def summarize_document(request: SummarizeDocumentRequest) -> dict:
        result = service.summarize_document(
            request.document_id,
            top_k=request.top_k,
            focus_query=request.focus_query,
        )
        if result is None:
            raise HTTPException(status_code=404, detail=f"Document '{request.document_id}' not found.")
        return result

    @app.post("/api/compare-documents")
    def compare_documents(request: CompareDocumentsRequest) -> dict:
        try:
            return service.compare_documents(
                request.document_ids,
                focus_query=request.focus_query,
                top_k_per_doc=request.top_k_per_doc,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/rebuild-index")
    def rebuild_index(_: RebuildRequest) -> dict:
        summary = service.rebuild_index()
        return {"message": "Index rebuilt successfully.", "summary": summary, "metrics": service.compute_runtime_metrics()}

    @app.get("/api/reports/evaluation")
    def evaluation_report() -> dict:
        report_path = config.reports_dir / "evaluation_report.json"
        if not report_path.exists():
            raise HTTPException(status_code=404, detail="Evaluation report not found. Run `python app.py evaluate`.")
        return json.loads(report_path.read_text(encoding="utf-8"))

    static_dir = config.project_root / "static"
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
    return app

from __future__ import annotations

import json
import logging
import re
import time
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from adaptive_retrieval import (
    VALID_RETRIEVAL_MODES,
    classify_query,
    fuse_scores,
    select_weights,
)
from bm25 import BM25Retriever
from chunking import RecursiveChunker
from conversation import ConversationManager
from config import AppConfig, load_config
from document_analysis import (
    compare_document_records,
    strip_internal_summary_fields,
    summarize_document_record,
)
from document_store import DocumentRegistry
from embeddings import BaseEmbedder, create_embedder
from legacy_tfidf import LegacyTFIDFRetriever
from llm import AnswerGenerator
from models import ChunkRecord
from pdf_utils import extract_pdf_pages, sha256_bytes
from query_decomposition import decompose_query, merge_subquery_evidence
from reranking import create_reranker
from vector_store import BaseVectorStore, create_vector_store
from verification import verify_answer as run_answer_verification


logger = logging.getLogger(__name__)


class RAGService:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.chunker = RecursiveChunker(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            separators=self.config.chunk_separators,
        )
        self.registry = DocumentRegistry(config)
        self.embedder: BaseEmbedder = create_embedder(self.config.embedding_model_name)
        self.vector_store: BaseVectorStore = create_vector_store(
            self.config.index_dir, self.config.vector_store_preference
        )
        self.reranker = create_reranker(self.config.enable_reranking, self.config.reranker_model_name)
        self.answer_generator = AnswerGenerator(config)
        self.conversations = ConversationManager(max_turns=self.config.max_conversation_turns)
        self.index_metadata_path = self.config.index_dir / "index_metadata.json"
        self.chunks_path = self.config.index_dir / "chunks.json"
        self.documents_path = self.config.index_dir / "documents_summary.json"
        self.chunk_records: list[ChunkRecord] = []
        self.legacy_retriever: LegacyTFIDFRetriever | None = None
        self.bm25_retriever: BM25Retriever | None = None
        self.runtime_stats: dict[str, float] = defaultdict(float)
        self.runtime_counters: dict[str, int] = defaultdict(int)
        self._load_or_build()

    def _load_or_build(self) -> None:
        if self.chunks_path.exists() and self.vector_store.load():
            self.chunk_records = [ChunkRecord(**item) for item in json.loads(self.chunks_path.read_text(encoding="utf-8"))]
            self.legacy_retriever = LegacyTFIDFRetriever(self.chunk_records)
            self.bm25_retriever = BM25Retriever(self.chunk_records)
            logger.info("Loaded %s chunks from persisted index.", len(self.chunk_records))
            return
        self.rebuild_index()

    def _build_text_documents(self) -> tuple[list[dict[str, Any]], list[ChunkRecord]]:
        documents: list[dict[str, Any]] = []
        chunks: list[ChunkRecord] = []

        def process_text_file(path: Path, is_uploaded: bool) -> None:
            text = path.read_text(encoding="utf-8")
            document_id = path.stem
            doc_record = {
                "document_id": document_id,
                "source_filename": path.name,
                "source_path": str(path),
                "source_type": "pdf-extracted" if is_uploaded else "text",
                "page_count": None,
                "is_uploaded": is_uploaded,
            }
            documents.append(doc_record)
            for idx, chunk_text in enumerate(self.chunker.split_text(text), start=1):
                chunks.append(
                    ChunkRecord(
                        chunk_id=f"{document_id}-{idx}",
                        document_id=document_id,
                        source_filename=path.name,
                        source_path=str(path),
                        source_type=doc_record["source_type"],
                        text=chunk_text,
                        page_number=None,
                        chunk_index=idx,
                        metadata={"is_uploaded": is_uploaded},
                    )
                )

        def process_uploaded_json(path: Path) -> None:
            payload = json.loads(path.read_text(encoding="utf-8"))
            source_filename = str(payload.get("source_filename", f"{path.stem}.pdf"))
            source_path = str(payload.get("source_path", path))
            pages = payload.get("pages", [])
            document_id = path.stem
            doc_record = {
                "document_id": document_id,
                "source_filename": source_filename,
                "source_path": source_path,
                "source_type": "pdf-extracted",
                "page_count": len(pages),
                "is_uploaded": True,
            }
            documents.append(doc_record)

            chunk_index = 1
            for page in pages:
                page_number = int(page.get("page_number", 0)) or None
                page_text = str(page.get("text", "")).strip()
                if not page_text:
                    continue
                for chunk_text in self.chunker.split_text(page_text):
                    chunks.append(
                        ChunkRecord(
                            chunk_id=f"{document_id}-{chunk_index}",
                            document_id=document_id,
                            source_filename=source_filename,
                            source_path=source_path,
                            source_type=doc_record["source_type"],
                            text=chunk_text,
                            page_number=page_number,
                            chunk_index=chunk_index,
                            metadata={"is_uploaded": True, "page_number": page_number},
                        )
                    )
                    chunk_index += 1

        for path in sorted(self.config.raw_dir.glob("*.txt")):
            process_text_file(path, is_uploaded=False)
        for path in sorted(self.config.uploaded_raw_dir.glob("*.json")):
            process_uploaded_json(path)
        for path in sorted(self.config.uploaded_raw_dir.glob("*.txt")):
            process_text_file(path, is_uploaded=True)
        return documents, chunks

    def rebuild_index(self) -> dict[str, Any]:
        self.config.index_dir.mkdir(parents=True, exist_ok=True)
        self.config.uploaded_raw_dir.mkdir(parents=True, exist_ok=True)
        self.config.uploads_dir.mkdir(parents=True, exist_ok=True)

        documents, chunks = self._build_text_documents()
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedder.encode(texts) if texts else np.zeros((0, self.embedder.dimension), dtype=np.float32)

        self.vector_store = create_vector_store(self.config.index_dir, self.config.vector_store_preference)
        self.vector_store.build(embeddings)
        self.vector_store.save()

        self.chunk_records = chunks
        self.legacy_retriever = LegacyTFIDFRetriever(chunks)
        self.bm25_retriever = BM25Retriever(chunks)

        self.chunks_path.write_text(json.dumps([chunk.to_dict() for chunk in chunks], indent=2), encoding="utf-8")
        self.documents_path.write_text(json.dumps(documents, indent=2), encoding="utf-8")

        metadata = {
            "embedding_model": self.embedder.model_name,
            "embedding_dimension": self.embedder.dimension,
            "vector_store": self.vector_store.backend_name,
            "document_count": len(documents),
            "chunk_count": len(chunks),
            "api_count": 14,
        }
        self.index_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        return metadata

    def _dense_search(self, question: str, top_k: int) -> list[tuple[ChunkRecord, float]]:
        start = time.perf_counter()
        query_embedding = self.embedder.encode([question])[0]
        matches = self.vector_store.search(query_embedding, top_k=top_k)
        results = [(self.chunk_records[index], score) for index, score in matches if index < len(self.chunk_records)]
        self._record_latency("dense_retrieval_latency_ms", (time.perf_counter() - start) * 1000)
        return results

    def _resolve_retrieval_mode(self, retrieval_mode: str | None = None) -> str:
        if retrieval_mode is not None:
            mode = retrieval_mode.lower()
            if mode not in VALID_RETRIEVAL_MODES:
                raise ValueError(f"Unsupported retrieval mode '{retrieval_mode}'. Expected one of {VALID_RETRIEVAL_MODES}.")
            return mode
        configured = (self.config.retrieval_mode or "adaptive").lower()
        if configured not in VALID_RETRIEVAL_MODES:
            raise ValueError(f"Unsupported retrieval mode '{configured}'. Expected one of {VALID_RETRIEVAL_MODES}.")
        if configured == "adaptive" and not self.config.enable_adaptive_retrieval:
            return "fixed"
        return configured

    def _legacy_rrf_fuse(
        self,
        dense_results: list[tuple[ChunkRecord, float]],
        bm25_results: list[tuple[ChunkRecord, float]],
        query_type: str,
    ) -> list[dict[str, Any]]:
        """Original unweighted Reciprocal Rank Fusion (RRF) preserved as baseline."""

        fused: dict[str, dict[str, Any]] = {}
        for rank, (chunk, score) in enumerate(dense_results, start=1):
            entry = fused.setdefault(
                chunk.chunk_id,
                {
                    "chunk": chunk,
                    "dense_score": 0.0,
                    "bm25_score": 0.0,
                    "normalized_dense_score": None,
                    "normalized_bm25_score": None,
                    "dense_weight": None,
                    "bm25_weight": None,
                    "query_type": query_type,
                    "retrieval_mode": "legacy_rrf",
                    "fused_score": 0.0,
                },
            )
            entry["dense_score"] = float(score)
            entry["fused_score"] += 1.0 / (60 + rank)

        for rank, (chunk, score) in enumerate(bm25_results, start=1):
            entry = fused.setdefault(
                chunk.chunk_id,
                {
                    "chunk": chunk,
                    "dense_score": 0.0,
                    "bm25_score": 0.0,
                    "normalized_dense_score": None,
                    "normalized_bm25_score": None,
                    "dense_weight": None,
                    "bm25_weight": None,
                    "query_type": query_type,
                    "retrieval_mode": "legacy_rrf",
                    "fused_score": 0.0,
                },
            )
            entry["bm25_score"] = float(score)
            entry["fused_score"] += 1.0 / (60 + rank)

        return sorted(fused.values(), key=lambda item: item["fused_score"], reverse=True)

    @staticmethod
    def _round_optional(value: float | None, digits: int = 4) -> float | None:
        return None if value is None else round(float(value), digits)

    def _hybrid_search(
        self,
        question: str,
        top_k: int,
        *,
        classification_query: str | None = None,
        retrieval_mode: str | None = None,
    ) -> list[dict[str, Any]]:
        mode = self._resolve_retrieval_mode(retrieval_mode)
        # Always classify the raw user question rather than prepended conversation context.
        classification = classify_query(classification_query if classification_query is not None else question)

        candidate_pool = max(top_k, self.config.retrieval_candidate_pool)
        dense_results = self._dense_search(question, top_k=candidate_pool)
        keyword_results = self.bm25_retriever.search(question, top_k=candidate_pool) if self.bm25_retriever else []

        if mode == "legacy_rrf":
            ranked = self._legacy_rrf_fuse(dense_results, keyword_results, query_type=classification.query_type)
        else:
            weights = select_weights(
                classification,
                mode=mode,
                fixed_weights=self.config.fixed_weights,
                adaptive_weights=self.config.adaptive_weights,
            )
            ranked = fuse_scores(
                dense_results,
                keyword_results,
                weights,
                normalization_method=self.config.score_normalization,
                query_type=classification.query_type,
                retrieval_mode=mode,
            )

        if self.config.enable_reranking:
            reranked = self.reranker.rerank(
                question, [(item["chunk"], float(item["fused_score"])) for item in ranked[:candidate_pool]]
            )
            reranked_lookup = {chunk.chunk_id: score for chunk, score in reranked}
            for item in ranked:
                if item["chunk"].chunk_id in reranked_lookup:
                    item["reranker_score"] = float(reranked_lookup[item["chunk"].chunk_id])
            ranked = sorted(
                [item for item in ranked if item["chunk"].chunk_id in reranked_lookup],
                key=lambda item: item.get("reranker_score", item["fused_score"]),
                reverse=True,
            )
        return ranked[:top_k]

    def retrieve_with_metadata(
        self,
        question: str,
        top_k: int | None = None,
        conversation_context: str = "",
        retrieval_mode: str | None = None,
    ) -> list[dict[str, Any]]:
        top_k = top_k or self.config.default_top_k
        start = time.perf_counter()
        retrieval_query = question if not conversation_context else f"{conversation_context}\n\nCurrent question: {question}"
        if self.config.enable_hybrid_retrieval:
            results = self._hybrid_search(
                retrieval_query,
                top_k=top_k,
                classification_query=question,
                retrieval_mode=retrieval_mode,
            )
        else:
            classification = classify_query(question)
            results = [
                {
                    "chunk": chunk,
                    "dense_score": float(score),
                    "bm25_score": 0.0,
                    "normalized_dense_score": None,
                    "normalized_bm25_score": None,
                    "dense_weight": 1.0,
                    "bm25_weight": 0.0,
                    "query_type": classification.query_type,
                    "retrieval_mode": "dense_only",
                    "fused_score": float(score),
                }
                for chunk, score in self._dense_search(retrieval_query, top_k=top_k)
            ]
        self._record_latency("retrieval_latency_ms", (time.perf_counter() - start) * 1000)
        return results

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        conversation_context: str = "",
        retrieval_mode: str | None = None,
    ) -> list[tuple[ChunkRecord, float]]:
        detailed_results = self.retrieve_with_metadata(
            question,
            top_k=top_k,
            conversation_context=conversation_context,
            retrieval_mode=retrieval_mode,
        )
        return [
            (item["chunk"], float(item.get("reranker_score", item.get("fused_score", 0.0))))
            for item in detailed_results
        ]

    def retrieve_legacy(self, question: str, top_k: int | None = None) -> list[tuple[ChunkRecord, float]]:
        if self.legacy_retriever is None:
            return []
        return self.legacy_retriever.search(question, top_k=top_k or self.config.default_top_k)

    def retrieve_with_decomposition(
        self,
        question: str,
        top_k: int | None = None,
        conversation_context: str = "",
        retrieval_mode: str | None = None,
        enable_decomposition: bool | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        resolved_top_k = top_k or self.config.default_top_k
        use_decomposition = (
            self.config.enable_query_decomposition if enable_decomposition is None else enable_decomposition
        )
        if not use_decomposition:
            items = self.retrieve_with_metadata(
                question,
                top_k=resolved_top_k,
                conversation_context=conversation_context,
                retrieval_mode=retrieval_mode,
            )
            for item in items:
                item.setdefault("matched_subqueries", [question])
                item.setdefault("subquery_coverage", 1.0)
            return items, {
                "original_query": question,
                "is_complex": False,
                "subqueries": [question],
                "reasons": ["decomposition_disabled"],
            }

        decomposition = decompose_query(question, max_subqueries=self.config.max_subqueries)
        if not decomposition.is_complex or len(decomposition.subqueries) <= 1:
            items = self.retrieve_with_metadata(
                question,
                top_k=resolved_top_k,
                conversation_context=conversation_context,
                retrieval_mode=retrieval_mode,
            )
            for item in items:
                item.setdefault("matched_subqueries", [question])
                item.setdefault("subquery_coverage", 1.0)
            return items, decomposition.to_dict()

        per_subquery_results: list[tuple[str, list[dict[str, Any]]]] = []
        for subquery in decomposition.subqueries:
            sub_items = self.retrieve_with_metadata(
                subquery,
                top_k=resolved_top_k,
                conversation_context=conversation_context,
                retrieval_mode=retrieval_mode,
            )
            per_subquery_results.append((subquery, sub_items))

        merged = merge_subquery_evidence(per_subquery_results, top_k=resolved_top_k)
        return merged, decomposition.to_dict()

    def verify_answer(self, answer: str, retrieved_chunks: list[ChunkRecord]) -> dict[str, Any]:
        result = run_answer_verification(
            answer,
            retrieved_chunks,
            supported_threshold=self.config.verification_supported_threshold,
            partial_threshold=self.config.verification_partial_threshold,
            min_support_ratio=self.config.verification_min_support_ratio,
        )
        return result.to_dict()

    def summarize_document(
        self,
        document_id: str,
        top_k: int = 6,
        focus_query: str | None = None,
    ) -> dict[str, Any] | None:
        summary = summarize_document_record(self, document_id, top_k=top_k, focus_query=focus_query)
        if summary is None:
            return None
        return strip_internal_summary_fields(summary)

    def compare_documents(
        self,
        document_ids: list[str],
        focus_query: str | None = None,
        top_k_per_doc: int = 6,
    ) -> dict[str, Any]:
        return compare_document_records(
            self,
            document_ids,
            focus_query=focus_query,
            top_k_per_doc=top_k_per_doc,
        )

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        conversation_id: str | None = None,
        retrieval_mode: str | None = None,
        enable_decomposition: bool | None = None,
    ) -> dict[str, Any]:
        conversation = self.conversations.get_or_create(conversation_id)
        conversation_context = self.conversations.build_context(conversation.conversation_id)
        retrieved_details, decomposition = self.retrieve_with_decomposition(
            question,
            top_k=top_k,
            conversation_context=conversation_context,
            retrieval_mode=retrieval_mode,
            enable_decomposition=enable_decomposition,
        )
        retrieved = [
            (item["chunk"], float(item.get("reranker_score", item.get("fused_score", 0.0))))
            for item in retrieved_details
        ]
        start = time.perf_counter()
        answer = self.answer_generator.generate(question, retrieved, conversation_context=conversation_context)
        self._record_latency("answer_latency_ms", (time.perf_counter() - start) * 1000)

        verification = (
            self.verify_answer(answer, [chunk for chunk, _ in retrieved])
            if self.config.enable_answer_verification
            else None
        )

        citations = []
        for idx, item in enumerate(retrieved_details, start=1):
            chunk = item["chunk"]
            score = float(item.get("reranker_score", item.get("fused_score", 0.0)))
            citations.append(
                {
                    "citation_number": idx,
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "source": chunk.source_filename,
                    "page_number": chunk.page_number,
                    "score": round(float(score), 4),
                    "fused_score": round(float(item.get("fused_score", 0.0)), 4),
                    "dense_score": round(float(item.get("dense_score", 0.0)), 4),
                    "bm25_score": round(float(item.get("bm25_score", 0.0)), 4),
                    "normalized_dense_score": self._round_optional(item.get("normalized_dense_score")),
                    "normalized_bm25_score": self._round_optional(item.get("normalized_bm25_score")),
                    "dense_weight": self._round_optional(item.get("dense_weight")),
                    "bm25_weight": self._round_optional(item.get("bm25_weight")),
                    "query_type": item.get("query_type"),
                    "retrieval_mode": item.get("retrieval_mode"),
                    "reranker_score": round(float(item.get("reranker_score", score)), 4),
                }
            )

        updated_conversation = self.conversations.append_turn(
            conversation.conversation_id,
            question=question,
            answer=answer,
            citations=citations,
        )

        return {
            "question": question,
            "answer": answer,
            "citations": citations,
            "mode": "hybrid_rag" if self.config.enable_hybrid_retrieval else "semantic_rag",
            "retrieval_mode": retrieved_details[0].get("retrieval_mode") if retrieved_details else self._resolve_retrieval_mode(retrieval_mode),
            "query_type": retrieved_details[0].get("query_type") if retrieved_details else classify_query(question).query_type,
            "subqueries": decomposition["subqueries"],
            "query_decomposition": decomposition,
            "verification": verification,
            "insufficient_evidence": verification["insufficient_evidence"] if verification else False,
            "warning": verification["warning"] if verification else None,
            "citation_validation": verification["citation_validation"] if verification else None,
            "conversation_id": updated_conversation.conversation_id,
            "conversation_summary": updated_conversation.summary,
            "conversation_turns": [turn.to_dict() for turn in updated_conversation.turns],
            "retrieved_chunks": [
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
                    "normalized_dense_score": self._round_optional(item.get("normalized_dense_score")),
                    "normalized_bm25_score": self._round_optional(item.get("normalized_bm25_score")),
                    "dense_weight": self._round_optional(item.get("dense_weight")),
                    "bm25_weight": self._round_optional(item.get("bm25_weight")),
                    "query_type": item.get("query_type"),
                    "retrieval_mode": item.get("retrieval_mode"),
                    "matched_subqueries": item.get("matched_subqueries", [question]),
                    "subquery_coverage": item.get("subquery_coverage", 1.0),
                    "reranker_score": round(float(item.get("reranker_score", item.get("fused_score", 0.0))), 4),
                    "metadata": item["chunk"].metadata,
                }
                for item in retrieved_details
            ],
        }

    def ask_stream(
        self,
        question: str,
        top_k: int | None = None,
        conversation_id: str | None = None,
        retrieval_mode: str | None = None,
        enable_decomposition: bool | None = None,
    ) -> tuple[dict[str, Any], Any]:
        conversation = self.conversations.get_or_create(conversation_id)
        conversation_context = self.conversations.build_context(conversation.conversation_id)
        retrieved_details, decomposition = self.retrieve_with_decomposition(
            question,
            top_k=top_k,
            conversation_context=conversation_context,
            retrieval_mode=retrieval_mode,
            enable_decomposition=enable_decomposition,
        )
        retrieved = [
            (item["chunk"], float(item.get("reranker_score", item.get("fused_score", 0.0))))
            for item in retrieved_details
        ]

        citations = []
        for idx, item in enumerate(retrieved_details, start=1):
            chunk = item["chunk"]
            score = float(item.get("reranker_score", item.get("fused_score", 0.0)))
            citations.append(
                {
                    "citation_number": idx,
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "source": chunk.source_filename,
                    "page_number": chunk.page_number,
                    "score": round(float(score), 4),
                    "fused_score": round(float(item.get("fused_score", 0.0)), 4),
                    "dense_score": round(float(item.get("dense_score", 0.0)), 4),
                    "bm25_score": round(float(item.get("bm25_score", 0.0)), 4),
                    "normalized_dense_score": self._round_optional(item.get("normalized_dense_score")),
                    "normalized_bm25_score": self._round_optional(item.get("normalized_bm25_score")),
                    "dense_weight": self._round_optional(item.get("dense_weight")),
                    "bm25_weight": self._round_optional(item.get("bm25_weight")),
                    "query_type": item.get("query_type"),
                    "retrieval_mode": item.get("retrieval_mode"),
                    "reranker_score": round(float(item.get("reranker_score", score)), 4),
                }
            )

        metadata = {
            "question": question,
            "mode": "hybrid_rag" if self.config.enable_hybrid_retrieval else "semantic_rag",
            "retrieval_mode": retrieved_details[0].get("retrieval_mode") if retrieved_details else self._resolve_retrieval_mode(retrieval_mode),
            "query_type": retrieved_details[0].get("query_type") if retrieved_details else classify_query(question).query_type,
            "subqueries": decomposition["subqueries"],
            "query_decomposition": decomposition,
            "conversation_id": conversation.conversation_id,
            "citations": citations,
            "retrieved_chunks": [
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
                    "normalized_dense_score": self._round_optional(item.get("normalized_dense_score")),
                    "normalized_bm25_score": self._round_optional(item.get("normalized_bm25_score")),
                    "dense_weight": self._round_optional(item.get("dense_weight")),
                    "bm25_weight": self._round_optional(item.get("bm25_weight")),
                    "query_type": item.get("query_type"),
                    "retrieval_mode": item.get("retrieval_mode"),
                    "matched_subqueries": item.get("matched_subqueries", [question]),
                    "subquery_coverage": item.get("subquery_coverage", 1.0),
                    "reranker_score": round(float(item.get("reranker_score", item.get("fused_score", 0.0))), 4),
                    "metadata": item["chunk"].metadata,
                }
                for item in retrieved_details
            ],
        }
        stream = self.answer_generator.stream_generate(question, retrieved, conversation_context=conversation_context)
        return metadata, stream

    def _record_latency(self, key: str, value: float) -> None:
        self.runtime_stats[key] += value
        self.runtime_counters[key] += 1

    def compute_runtime_metrics(self) -> dict[str, Any]:
        metadata = self._read_index_metadata()
        vector_size_mb = 0.0
        vector_file = self.config.index_dir / "embeddings.npy"
        if vector_file.exists():
            vector_size_mb = round(vector_file.stat().st_size / (1024 * 1024), 4)
        elif (self.config.index_dir / "faiss.index").exists():
            vector_size_mb = round((self.config.index_dir / "faiss.index").stat().st_size / (1024 * 1024), 4)

        return {
            "indexed_documents": metadata.get("document_count", len(self.list_documents())),
            "total_chunks": metadata.get("chunk_count", len(self.chunk_records)),
            "embedding_dimension": metadata.get("embedding_dimension", self.embedder.dimension),
            "vector_database": metadata.get("vector_store", self.vector_store.backend_name),
            "vector_database_size_mb": vector_size_mb,
            "api_count": max(int(metadata.get("api_count", 0) or 0), 14),
            "reranker": self.reranker.model_name,
            "hybrid_retrieval": self.config.enable_hybrid_retrieval,
            "adaptive_retrieval": self._resolve_retrieval_mode() == "adaptive",
            "retrieval_mode": self._resolve_retrieval_mode(),
            "score_normalization": self.config.score_normalization,
            "active_conversations": len(self.conversations._conversations),
            "average_retrieval_latency_ms": self._average_latency("retrieval_latency_ms"),
            "average_answer_latency_ms": self._average_latency("answer_latency_ms"),
            "embedding_model": metadata.get("embedding_model", self.embedder.model_name),
        }

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        state = self.conversations.get(conversation_id)
        return state.to_dict() if state else None

    def delete_conversation(self, conversation_id: str) -> bool:
        return self.conversations.delete(conversation_id)

    def _average_latency(self, key: str) -> float:
        count = self.runtime_counters.get(key, 0)
        if count == 0:
            return 0.0
        return round(self.runtime_stats[key] / count, 3)

    def _read_index_metadata(self) -> dict[str, Any]:
        if not self.index_metadata_path.exists():
            return {}
        return json.loads(self.index_metadata_path.read_text(encoding="utf-8"))

    def list_documents(self) -> list[dict[str, Any]]:
        summary: dict[str, dict[str, Any]] = {}
        for chunk in self.chunk_records:
            registry_record = self.registry.documents.get(chunk.document_id)
            record = summary.setdefault(
                chunk.document_id,
                {
                    "document_id": chunk.document_id,
                    "source_filename": chunk.source_filename,
                    "source_type": chunk.source_type,
                    "chunk_count": 0,
                    "page_count": registry_record.page_count if registry_record else None,
                    "is_uploaded": bool(chunk.metadata.get("is_uploaded")),
                },
            )
            record["chunk_count"] += 1
            if (registry_record is None or registry_record.page_count is None) and chunk.page_number is not None:
                record["page_count"] = max(record["page_count"] or 0, chunk.page_number)
        return sorted(summary.values(), key=lambda item: item["source_filename"])

    def get_document_chunks(self, document_id: str) -> list[dict[str, Any]]:
        return [chunk.to_dict() for chunk in self.chunk_records if chunk.document_id == document_id]

    def delete_document(self, document_id: str) -> dict[str, Any]:
        targets = [
            self.config.uploaded_raw_dir / f"{document_id}.txt",
            self.config.uploaded_raw_dir / f"{document_id}.json",
            self.config.uploads_dir / f"{document_id}.pdf",
        ]
        deleted = False
        for path in targets:
            if path.exists():
                path.unlink()
                deleted = True
        existed_in_registry = self.registry.documents.pop(document_id, None) is not None
        if existed_in_registry:
            self.registry.save()
        if deleted or existed_in_registry:
            self.rebuild_index()
        return {"deleted": deleted or existed_in_registry, "document_id": document_id}

    def _allocate_document_id(self, filename: str, reserved_ids: set[str]) -> str:
        base = re.sub(r"[^a-zA-Z0-9_]+", "_", Path(filename).stem).strip("_") or "uploaded_document"
        if base not in reserved_ids:
            reserved_ids.add(base)
            return base
        counter = 2
        while f"{base}_{counter}" in reserved_ids:
            counter += 1
        candidate = f"{base}_{counter}"
        reserved_ids.add(candidate)
        return candidate

    def upload_documents(self, files: list[tuple[str, bytes]]) -> dict[str, Any]:
        self.config.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.config.uploaded_raw_dir.mkdir(parents=True, exist_ok=True)

        uploaded_items: list[dict[str, Any]] = []
        skipped_duplicates: list[str] = []
        seen_hashes = {record.sha256 for record in self.registry.documents.values()}
        for existing_pdf in self.config.uploads_dir.glob("*.pdf"):
            if existing_pdf.stem not in self.registry.documents:
                seen_hashes.add(sha256_bytes(existing_pdf.read_bytes()))

        reserved_ids: set[str] = set(self.registry.documents.keys())
        for path in self.config.raw_dir.glob("*.txt"):
            reserved_ids.add(path.stem)
        for path in self.config.uploads_dir.glob("*.pdf"):
            reserved_ids.add(path.stem)
        for path in self.config.uploaded_raw_dir.glob("*.json"):
            reserved_ids.add(path.stem)
        for path in self.config.uploaded_raw_dir.glob("*.txt"):
            reserved_ids.add(path.stem)

        staged_files: list[dict[str, Any]] = []

        # Validate, deduplicate, and extract every PDF in a temp directory before touching the live corpus or index.
        with TemporaryDirectory(prefix="rag-upload-", dir=self.config.project_root) as temp_dir:
            temp_root = Path(temp_dir)
            for raw_filename, payload in files:
                filename = Path(raw_filename).name
                if not filename or not filename.lower().endswith(".pdf"):
                    raise ValueError(f"Only PDF uploads are supported (got '{filename or raw_filename}').")
                if not payload:
                    raise ValueError(f"Uploaded PDF '{filename}' is empty.")

                digest = sha256_bytes(payload)
                if digest in seen_hashes:
                    skipped_duplicates.append(filename)
                    continue
                seen_hashes.add(digest)

                document_id = self._allocate_document_id(filename, reserved_ids)
                temp_pdf_path = temp_root / f"{document_id}.pdf"
                temp_pdf_path.write_bytes(payload)

                try:
                    pages, parser = extract_pdf_pages(temp_pdf_path)
                except Exception as exc:
                    raise RuntimeError(f"Failed to extract text from '{filename}': {exc}") from exc

                extracted_pages = [
                    {"page_number": index, "text": page_text}
                    for index, page_text in enumerate(pages, start=1)
                    if page_text.strip()
                ]
                if not extracted_pages:
                    raise RuntimeError(f"Uploaded PDF '{filename}' contains no extractable text.")

                page_payload = {
                    "source_filename": filename,
                    "source_path": str(self.config.uploads_dir / f"{document_id}.pdf"),
                    "parser": parser,
                    "pages": extracted_pages,
                }
                staged_files.append(
                    {
                        "document_id": document_id,
                        "filename": filename,
                        "payload": payload,
                        "sha256": digest,
                        "page_count": len(extracted_pages),
                        "parser": parser,
                        "page_payload": page_payload,
                    }
                )

        if not staged_files:
            return {
                "uploaded": uploaded_items,
                "skipped_duplicates": skipped_duplicates,
                "documents": self.list_documents(),
                "metrics": self.compute_runtime_metrics(),
                "summary": self._read_index_metadata(),
            }

        # Append staged PDFs while preserving existing uploaded documents and base TXT files.
        written_paths: list[Path] = []
        added_ids: list[str] = []
        try:
            for item in staged_files:
                document_id = item["document_id"]
                pdf_path = self.config.uploads_dir / f"{document_id}.pdf"
                json_path = self.config.uploaded_raw_dir / f"{document_id}.json"

                pdf_path.write_bytes(item["payload"])
                written_paths.append(pdf_path)
                json_path.write_text(json.dumps(item["page_payload"], indent=2), encoding="utf-8")
                written_paths.append(json_path)

                self.registry.upsert_uploaded(
                    filename=item["filename"],
                    source_path=pdf_path,
                    sha256=item["sha256"],
                    page_count=item["page_count"],
                )
                added_ids.append(document_id)

                uploaded_items.append(
                    {
                        "document_id": document_id,
                        "filename": item["filename"],
                        "stored_pdf": pdf_path.name,
                        "stored_text": json_path.name,
                        "page_count": item["page_count"],
                        "parser": item["parser"],
                    }
                )

            summary = self.rebuild_index()
        except Exception:
            for path in written_paths:
                if path.exists():
                    path.unlink()
            for document_id in added_ids:
                self.registry.documents.pop(document_id, None)
            if added_ids:
                self.registry.save()
            raise

        return {
            "uploaded": uploaded_items,
            "skipped_duplicates": skipped_duplicates,
            "documents": self.list_documents(),
            "metrics": self.compute_runtime_metrics(),
            "summary": summary,
        }

    def evaluate(
        self,
        evaluation_set: list[dict[str, Any]],
        top_k: int = 5,
        retrieval_mode: str | None = None,
        write_metrics: bool = True,
    ) -> dict[str, Any]:
        active_mode = self._resolve_retrieval_mode(retrieval_mode)
        hits = 0
        precision_scores: list[float] = []
        recall_scores: list[float] = []
        reciprocal_ranks: list[float] = []
        latencies_ms: list[float] = []
        query_type_counts: dict[str, int] = defaultdict(int)
        by_type: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: {"hits": [], "precision": [], "recall": [], "mrr": [], "latency_ms": []}
        )
        details: list[dict[str, Any]] = []

        for case in evaluation_set:
            start = time.perf_counter()
            retrieved_details = self.retrieve_with_metadata(
                case["query"], top_k=top_k, retrieval_mode=active_mode
            )
            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies_ms.append(elapsed_ms)

            retrieved_sources = [item["chunk"].source_filename for item in retrieved_details]
            relevant = set(case["relevant_sources"])
            matched_positions = [idx for idx, source in enumerate(retrieved_sources, start=1) if source in relevant]

            hit = bool(matched_positions)
            hits += int(hit)
            precision = sum(1 for source in retrieved_sources if source in relevant) / max(len(retrieved_sources), 1)
            recall = sum(1 for source in relevant if source in retrieved_sources) / max(len(relevant), 1)
            mrr = 1 / matched_positions[0] if matched_positions else 0.0
            precision_scores.append(precision)
            recall_scores.append(recall)
            reciprocal_ranks.append(mrr)

            qtype = (
                retrieved_details[0].get("query_type")
                if retrieved_details
                else classify_query(case["query"]).query_type
            )
            query_type_counts[qtype] += 1
            by_type[qtype]["hits"].append(float(hit))
            by_type[qtype]["precision"].append(precision)
            by_type[qtype]["recall"].append(recall)
            by_type[qtype]["mrr"].append(mrr)
            by_type[qtype]["latency_ms"].append(elapsed_ms)

            top_item = retrieved_details[0] if retrieved_details else {}
            details.append(
                {
                    "query": case["query"],
                    "query_type": qtype,
                    "retrieval_mode": active_mode,
                    "relevant_sources": sorted(relevant),
                    "retrieved_sources": retrieved_sources,
                    "hit": hit,
                    "precision_at_k": round(precision, 4),
                    "recall_at_k": round(recall, 4),
                    "mrr": round(mrr, 4),
                    "latency_ms": round(elapsed_ms, 3),
                    "bm25_weight": self._round_optional(top_item.get("bm25_weight")),
                    "dense_weight": self._round_optional(top_item.get("dense_weight")),
                    "top_score": round(float(top_item.get("reranker_score", top_item.get("fused_score", 0.0))), 4)
                    if top_item
                    else 0.0,
                }
            )

        metrics_by_query_type = {
            qtype: {
                "query_count": len(vals["hits"]),
                "retrieval_hit_rate": round(sum(vals["hits"]) / max(len(vals["hits"]), 1), 4),
                "precision_at_k": round(sum(vals["precision"]) / max(len(vals["precision"]), 1), 4),
                "recall_at_k": round(sum(vals["recall"]) / max(len(vals["recall"]), 1), 4),
                "mean_reciprocal_rank": round(sum(vals["mrr"]) / max(len(vals["mrr"]), 1), 4),
                "average_retrieval_latency_ms": round(sum(vals["latency_ms"]) / max(len(vals["latency_ms"]), 1), 3),
            }
            for qtype, vals in sorted(by_type.items())
        }

        report = {
            "retrieval_mode": active_mode,
            "score_normalization": self.config.score_normalization if active_mode != "legacy_rrf" else None,
            "top_k": top_k,
            "query_count": len(evaluation_set),
            "retrieval_hit_rate": round(hits / max(len(evaluation_set), 1), 4),
            "precision_at_k": round(sum(precision_scores) / max(len(precision_scores), 1), 4),
            "recall_at_k": round(sum(recall_scores) / max(len(recall_scores), 1), 4),
            "mean_reciprocal_rank": round(sum(reciprocal_ranks) / max(len(reciprocal_ranks), 1), 4),
            "average_retrieval_latency_ms": round(sum(latencies_ms) / max(len(latencies_ms), 1), 3),
            "query_type_counts": dict(sorted(query_type_counts.items())),
            "metrics_by_query_type": metrics_by_query_type,
            "details": details,
        }
        if write_metrics:
            metrics_path = self.config.reports_dir / "metrics.json"
            self.config.reports_dir.mkdir(parents=True, exist_ok=True)
            combined_metrics = {"runtime": self.compute_runtime_metrics(), "evaluation": report}
            metrics_path.write_text(json.dumps(combined_metrics, indent=2), encoding="utf-8")
        return report

    def compare_retrieval_modes(
        self,
        evaluation_set: list[dict[str, Any]],
        top_k: int = 5,
        modes: tuple[str, ...] = VALID_RETRIEVAL_MODES,
    ) -> dict[str, Any]:
        """Evaluate multiple retrieval modes on the exact same corpus and query set."""

        reports: dict[str, dict[str, Any]] = {}
        for mode in modes:
            reports[mode] = self.evaluate(evaluation_set, top_k=top_k, retrieval_mode=mode, write_metrics=False)

        def _delta(left: dict[str, Any], right: dict[str, Any]) -> dict[str, float]:
            return {
                "retrieval_hit_rate": round(left["retrieval_hit_rate"] - right["retrieval_hit_rate"], 4),
                "precision_at_k": round(left["precision_at_k"] - right["precision_at_k"], 4),
                "recall_at_k": round(left["recall_at_k"] - right["recall_at_k"], 4),
                "mean_reciprocal_rank": round(left["mean_reciprocal_rank"] - right["mean_reciprocal_rank"], 4),
                "average_retrieval_latency_ms": round(
                    left["average_retrieval_latency_ms"] - right["average_retrieval_latency_ms"], 3
                ),
            }

        summary = {
            mode: {
                "retrieval_hit_rate": rep["retrieval_hit_rate"],
                "precision_at_k": rep["precision_at_k"],
                "recall_at_k": rep["recall_at_k"],
                "mean_reciprocal_rank": rep["mean_reciprocal_rank"],
                "average_retrieval_latency_ms": rep["average_retrieval_latency_ms"],
                "query_type_counts": rep["query_type_counts"],
                "metrics_by_query_type": rep["metrics_by_query_type"],
            }
            for mode, rep in reports.items()
        }

        deltas: dict[str, dict[str, float]] = {}
        if "fixed" in reports and "legacy_rrf" in reports:
            deltas["fixed_vs_legacy_rrf"] = _delta(reports["fixed"], reports["legacy_rrf"])
        if "adaptive" in reports and "legacy_rrf" in reports:
            deltas["adaptive_vs_legacy_rrf"] = _delta(reports["adaptive"], reports["legacy_rrf"])
        if "adaptive" in reports and "fixed" in reports:
            deltas["adaptive_vs_fixed"] = _delta(reports["adaptive"], reports["fixed"])

        per_query: list[dict[str, Any]] = []
        for idx, case in enumerate(evaluation_set):
            mode_entries = {mode: reports[mode]["details"][idx] for mode in modes}
            entry_deltas: dict[str, dict[str, Any]] = {}
            pairs = [
                ("fixed_vs_legacy_rrf", "fixed", "legacy_rrf"),
                ("adaptive_vs_legacy_rrf", "adaptive", "legacy_rrf"),
                ("adaptive_vs_fixed", "adaptive", "fixed"),
            ]
            for label, left_mode, right_mode in pairs:
                if left_mode in mode_entries and right_mode in mode_entries:
                    lm, rm = mode_entries[left_mode], mode_entries[right_mode]
                    entry_deltas[label] = {
                        "precision_at_k": round(lm["precision_at_k"] - rm["precision_at_k"], 4),
                        "recall_at_k": round(lm["recall_at_k"] - rm["recall_at_k"], 4),
                        "mrr": round(lm["mrr"] - rm["mrr"], 4),
                        "latency_ms": round(lm["latency_ms"] - rm["latency_ms"], 3),
                        "ranking_changed": lm["retrieved_sources"] != rm["retrieved_sources"],
                    }

            per_query.append(
                {
                    "query": case["query"],
                    "query_type": classify_query(case["query"]).query_type,
                    "relevant_sources": sorted(set(case["relevant_sources"])),
                    "modes": {
                        mode: {
                            "retrieved_sources": d["retrieved_sources"],
                            "hit": d["hit"],
                            "precision_at_k": d["precision_at_k"],
                            "recall_at_k": d["recall_at_k"],
                            "mrr": d["mrr"],
                            "latency_ms": d["latency_ms"],
                            "bm25_weight": d["bm25_weight"],
                            "dense_weight": d["dense_weight"],
                        }
                        for mode, d in mode_entries.items()
                    },
                    "deltas": entry_deltas,
                }
            )

        return {
            "top_k": top_k,
            "query_count": len(evaluation_set),
            "corpus_documents": len(self.list_documents()),
            "corpus_chunks": len(self.chunk_records),
            "vector_database": self.vector_store.backend_name,
            "embedding_model": self.embedder.model_name,
            "reranker": self.reranker.model_name,
            "score_normalization": self.config.score_normalization,
            "fixed_weights": self.config.fixed_weights,
            "adaptive_weights": self.config.adaptive_weights,
            "modes": list(modes),
            "summary": summary,
            "deltas": deltas,
            "per_query": per_query,
        }

    def corpus_stats(self) -> dict[str, Any]:
        docs = self.list_documents()
        return {
            "documents": len(docs),
            "chunks": len(self.chunk_records),
            "sources": [doc["source_filename"] for doc in docs],
            "uploaded_documents": sum(1 for doc in docs if doc["is_uploaded"]),
            "metrics": self.compute_runtime_metrics(),
        }


_service: RAGService | None = None


def build_service() -> RAGService:
    global _service
    if _service is None:
        _service = RAGService(load_config())
    return _service

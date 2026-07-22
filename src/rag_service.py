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

from bm25 import BM25Retriever
from chunking import RecursiveChunker
from conversation import ConversationManager
from config import AppConfig, load_config
from document_store import DocumentRegistry
from embeddings import BaseEmbedder, create_embedder
from legacy_tfidf import LegacyTFIDFRetriever
from llm import AnswerGenerator
from models import ChunkRecord
from pdf_utils import extract_pdf_pages, sha256_bytes
from reranking import create_reranker
from vector_store import BaseVectorStore, create_vector_store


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

    def _hybrid_search(self, question: str, top_k: int) -> list[dict[str, Any]]:
        candidate_pool = max(top_k, self.config.retrieval_candidate_pool)
        dense_results = self._dense_search(question, top_k=candidate_pool)
        keyword_results = self.bm25_retriever.search(question, top_k=candidate_pool) if self.bm25_retriever else []

        fused: dict[str, dict[str, Any]] = {}
        for rank, (chunk, score) in enumerate(dense_results, start=1):
            entry = fused.setdefault(
                chunk.chunk_id,
                {"chunk": chunk, "dense_score": 0.0, "bm25_score": 0.0, "fused_score": 0.0},
            )
            entry["dense_score"] = float(score)
            entry["fused_score"] += 1.0 / (60 + rank)

        for rank, (chunk, score) in enumerate(keyword_results, start=1):
            entry = fused.setdefault(
                chunk.chunk_id,
                {"chunk": chunk, "dense_score": 0.0, "bm25_score": 0.0, "fused_score": 0.0},
            )
            entry["bm25_score"] = float(score)
            entry["fused_score"] += 1.0 / (60 + rank)

        ranked = sorted(fused.values(), key=lambda item: item["fused_score"], reverse=True)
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
        self, question: str, top_k: int | None = None, conversation_context: str = ""
    ) -> list[dict[str, Any]]:
        top_k = top_k or self.config.default_top_k
        start = time.perf_counter()
        retrieval_query = question if not conversation_context else f"{conversation_context}\n\nCurrent question: {question}"
        if self.config.enable_hybrid_retrieval:
            results = self._hybrid_search(retrieval_query, top_k=top_k)
        else:
            results = [
                {
                    "chunk": chunk,
                    "dense_score": float(score),
                    "bm25_score": 0.0,
                    "fused_score": float(score),
                }
                for chunk, score in self._dense_search(retrieval_query, top_k=top_k)
            ]
        self._record_latency("retrieval_latency_ms", (time.perf_counter() - start) * 1000)
        return results

    def retrieve(
        self, question: str, top_k: int | None = None, conversation_context: str = ""
    ) -> list[tuple[ChunkRecord, float]]:
        detailed_results = self.retrieve_with_metadata(question, top_k=top_k, conversation_context=conversation_context)
        return [
            (item["chunk"], float(item.get("reranker_score", item.get("fused_score", 0.0))))
            for item in detailed_results
        ]

    def retrieve_legacy(self, question: str, top_k: int | None = None) -> list[tuple[ChunkRecord, float]]:
        if self.legacy_retriever is None:
            return []
        return self.legacy_retriever.search(question, top_k=top_k or self.config.default_top_k)

    def ask(self, question: str, top_k: int | None = None, conversation_id: str | None = None) -> dict[str, Any]:
        conversation = self.conversations.get_or_create(conversation_id)
        conversation_context = self.conversations.build_context(conversation.conversation_id)
        retrieved_details = self.retrieve_with_metadata(question, top_k=top_k, conversation_context=conversation_context)
        retrieved = [
            (item["chunk"], float(item.get("reranker_score", item.get("fused_score", 0.0))))
            for item in retrieved_details
        ]
        start = time.perf_counter()
        answer = self.answer_generator.generate(question, retrieved, conversation_context=conversation_context)
        self._record_latency("answer_latency_ms", (time.perf_counter() - start) * 1000)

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
                    "dense_score": round(float(item.get("dense_score", 0.0)), 4),
                    "bm25_score": round(float(item.get("bm25_score", 0.0)), 4),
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
                    "dense_score": round(float(item.get("dense_score", 0.0)), 4),
                    "bm25_score": round(float(item.get("bm25_score", 0.0)), 4),
                    "reranker_score": round(float(item.get("reranker_score", item.get("fused_score", 0.0))), 4),
                    "metadata": item["chunk"].metadata,
                }
                for item in retrieved_details
            ],
        }

    def ask_stream(
        self, question: str, top_k: int | None = None, conversation_id: str | None = None
    ) -> tuple[dict[str, Any], Any]:
        conversation = self.conversations.get_or_create(conversation_id)
        conversation_context = self.conversations.build_context(conversation.conversation_id)
        retrieved_details = self.retrieve_with_metadata(question, top_k=top_k, conversation_context=conversation_context)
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
                    "dense_score": round(float(item.get("dense_score", 0.0)), 4),
                    "bm25_score": round(float(item.get("bm25_score", 0.0)), 4),
                    "reranker_score": round(float(item.get("reranker_score", score)), 4),
                }
            )

        metadata = {
            "question": question,
            "mode": "hybrid_rag" if self.config.enable_hybrid_retrieval else "semantic_rag",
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
                    "dense_score": round(float(item.get("dense_score", 0.0)), 4),
                    "bm25_score": round(float(item.get("bm25_score", 0.0)), 4),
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
                    "page_count": registry_record.page_count if registry_record else chunk.page_number,
                    "is_uploaded": bool(chunk.metadata.get("is_uploaded")),
                },
            )
            record["chunk_count"] += 1
        return sorted(summary.values(), key=lambda item: item["source_filename"])

    def get_document_chunks(self, document_id: str) -> list[dict[str, Any]]:
        return [chunk.to_dict() for chunk in self.chunk_records if chunk.document_id == document_id]

    def delete_document(self, document_id: str) -> dict[str, Any]:
        targets = list(self.config.uploaded_raw_dir.glob(f"{document_id}*.txt"))
        targets.extend(self.config.uploaded_raw_dir.glob(f"{document_id}*.json"))
        pdf_targets = list(self.config.uploads_dir.glob(f"{document_id}*.pdf"))
        deleted = False
        for path in targets + pdf_targets:
            if path.exists():
                path.unlink()
                deleted = True
        self.registry.documents.pop(document_id, None)
        self.registry.save()
        self.rebuild_index()
        return {"deleted": deleted, "document_id": document_id}

    def upload_documents(self, files: list[tuple[str, bytes]]) -> dict[str, Any]:
        self.config.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.config.uploaded_raw_dir.mkdir(parents=True, exist_ok=True)

        uploaded_items: list[dict[str, Any]] = []
        skipped_duplicates: list[str] = []
        seen_hashes = {record.sha256 for record in self.registry.documents.values() if not record.is_uploaded}
        staged_files: list[dict[str, Any]] = []

        with TemporaryDirectory(prefix="rag-upload-", dir=self.config.project_root) as temp_dir:
            temp_root = Path(temp_dir)
            for filename, payload in files:
                digest = sha256_bytes(payload)
                if digest in seen_hashes:
                    skipped_duplicates.append(filename)
                    continue
                seen_hashes.add(digest)

                safe_stem = re.sub(r"[^a-zA-Z0-9_]+", "_", Path(filename).stem).strip("_") or "uploaded_document"
                temp_pdf_path = temp_root / f"{safe_stem}.pdf"
                temp_pdf_path.write_bytes(payload)

                pages, parser = extract_pdf_pages(temp_pdf_path)
                page_payload = {
                    "source_filename": filename,
                    "source_path": str(self.config.uploads_dir / f"{safe_stem}.pdf"),
                    "parser": parser,
                    "pages": [
                        {"page_number": index, "text": page_text}
                        for index, page_text in enumerate(pages, start=1)
                        if page_text.strip()
                    ],
                }
                staged_files.append(
                    {
                        "filename": filename,
                        "safe_stem": safe_stem,
                        "payload": payload,
                        "sha256": digest,
                        "page_count": len(page_payload["pages"]),
                        "parser": parser,
                        "page_payload": page_payload,
                    }
                )

        # Replace the previous uploaded working set only after extraction succeeds for the new batch.
        for path in self.config.uploads_dir.glob("*.pdf"):
            path.unlink()
        for path in self.config.uploaded_raw_dir.glob("*.txt"):
            path.unlink()
        for path in self.config.uploaded_raw_dir.glob("*.json"):
            path.unlink()
        self.registry.clear_uploaded()

        for item in staged_files:
            pdf_path = self.config.uploads_dir / f"{item['safe_stem']}.pdf"
            pdf_path.write_bytes(item["payload"])
            json_path = self.config.uploaded_raw_dir / f"{item['safe_stem']}.json"
            json_path.write_text(json.dumps(item["page_payload"], indent=2), encoding="utf-8")
            self.registry.upsert_uploaded(
                filename=item["filename"],
                source_path=pdf_path,
                sha256=item["sha256"],
                page_count=item["page_count"],
            )
            uploaded_items.append(
                {
                    "filename": item["filename"],
                    "stored_pdf": pdf_path.name,
                    "stored_text": json_path.name,
                    "page_count": item["page_count"],
                    "parser": item["parser"],
                }
            )

        summary = self.rebuild_index()
        return {
            "uploaded": uploaded_items,
            "skipped_duplicates": skipped_duplicates,
            "documents": self.list_documents(),
            "metrics": self.compute_runtime_metrics(),
            "summary": summary,
        }

    def evaluate(self, evaluation_set: list[dict[str, Any]], top_k: int = 5) -> dict[str, Any]:
        hits = 0
        precision_scores: list[float] = []
        recall_scores: list[float] = []
        reciprocal_ranks: list[float] = []
        details: list[dict[str, Any]] = []

        for case in evaluation_set:
            retrieved = self.retrieve(case["query"], top_k=top_k)
            retrieved_sources = [chunk.source_filename for chunk, _ in retrieved]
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
            details.append(
                {
                    "query": case["query"],
                    "relevant_sources": list(relevant),
                    "retrieved_sources": retrieved_sources,
                    "hit": hit,
                    "precision_at_k": round(precision, 4),
                    "recall_at_k": round(recall, 4),
                    "mrr": round(mrr, 4),
                }
            )

        report = {
            "query_count": len(evaluation_set),
            "retrieval_hit_rate": round(hits / max(len(evaluation_set), 1), 4),
            "precision_at_k": round(sum(precision_scores) / max(len(precision_scores), 1), 4),
            "recall_at_k": round(sum(recall_scores) / max(len(recall_scores), 1), 4),
            "mean_reciprocal_rank": round(sum(reciprocal_ranks) / max(len(reciprocal_ranks), 1), 4),
            "details": details,
        }
        metrics_path = self.config.reports_dir / "metrics.json"
        self.config.reports_dir.mkdir(parents=True, exist_ok=True)
        combined_metrics = {"runtime": self.compute_runtime_metrics(), "evaluation": report}
        metrics_path.write_text(json.dumps(combined_metrics, indent=2), encoding="utf-8")
        return report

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

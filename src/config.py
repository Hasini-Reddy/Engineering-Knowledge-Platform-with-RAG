from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from adaptive_retrieval import DEFAULT_ADAPTIVE_WEIGHTS, DEFAULT_FIXED_WEIGHTS


@dataclass
class AppConfig:
    project_root: Path
    raw_dir: Path
    uploaded_raw_dir: Path
    uploads_dir: Path
    processed_dir: Path
    index_dir: Path
    reports_dir: Path
    api_prefix: str
    app_name: str
    chunk_size: int
    chunk_overlap: int
    chunk_separators: list[str]
    default_top_k: int
    retrieval_candidate_pool: int
    embedding_model_name: str
    enable_hybrid_retrieval: bool
    reranker_model_name: str
    vector_store_preference: str
    enable_reranking: bool
    llm_provider: str
    llm_model: str
    openai_api_key: str
    openai_base_url: str
    ollama_base_url: str
    llm_temperature: float
    max_context_chunks: int
    max_conversation_turns: int
    log_level: str
    enable_adaptive_retrieval: bool = True
    retrieval_mode: str = "adaptive"
    score_normalization: str = "minmax"
    fixed_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_FIXED_WEIGHTS))
    adaptive_weights: dict[str, dict[str, float]] = field(
        default_factory=lambda: {key: dict(val) for key, val in DEFAULT_ADAPTIVE_WEIGHTS.items()}
    )
    enable_query_decomposition: bool = True
    max_subqueries: int = 4
    enable_answer_verification: bool = True
    verification_supported_threshold: float = 0.55
    verification_partial_threshold: float = 0.30
    verification_min_support_ratio: float = 0.60


def _load_yaml(project_root: Path) -> dict[str, Any]:
    config_path = project_root / "config.yaml"
    if not config_path.exists():
        return {}
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}


def load_config(project_root: Path | None = None) -> AppConfig:
    root = project_root or Path(__file__).resolve().parents[1]
    payload = _load_yaml(root)
    app = payload.get("app", {})
    chunking = payload.get("chunking", {})
    retrieval = payload.get("retrieval", {})
    llm = payload.get("llm", {})
    paths = payload.get("paths", {})
    logging_cfg = payload.get("logging", {})
    verification_cfg = payload.get("verification", {})

    return AppConfig(
        project_root=root,
        raw_dir=root / paths.get("raw_dir", "data/raw"),
        uploaded_raw_dir=root / paths.get("uploaded_raw_dir", "data/uploaded_raw"),
        uploads_dir=root / paths.get("uploads_dir", "data/uploads"),
        processed_dir=root / paths.get("processed_dir", "data/processed"),
        index_dir=root / paths.get("index_dir", "data/index"),
        reports_dir=root / paths.get("reports_dir", "reports"),
        api_prefix=app.get("api_prefix", "/api"),
        app_name=app.get("name", "Engineering Knowledge Platform"),
        chunk_size=int(os.getenv("RAG_CHUNK_SIZE", chunking.get("chunk_size", 600))),
        chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", chunking.get("chunk_overlap", 120))),
        chunk_separators=list(chunking.get("separators", ["\n\n", "\n", ". ", " "])),
        default_top_k=int(os.getenv("RAG_TOP_K", retrieval.get("top_k", 5))),
        retrieval_candidate_pool=int(os.getenv("RETRIEVAL_CANDIDATE_POOL", retrieval.get("candidate_pool", 20))),
        embedding_model_name=os.getenv(
            "EMBEDDING_MODEL_NAME",
            retrieval.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
        ),
        enable_hybrid_retrieval=str(
            os.getenv("ENABLE_HYBRID_RETRIEVAL", retrieval.get("enable_hybrid_retrieval", True))
        ).lower()
        in {"1", "true", "yes"},
        reranker_model_name=os.getenv(
            "RERANKER_MODEL_NAME",
            retrieval.get("reranker_model", "BAAI/bge-reranker-base"),
        ),
        vector_store_preference=os.getenv("VECTOR_STORE", retrieval.get("vector_store", "auto")),
        enable_reranking=str(os.getenv("ENABLE_RERANKING", retrieval.get("enable_reranking", False))).lower()
        in {"1", "true", "yes"},
        llm_provider=os.getenv("LLM_PROVIDER", llm.get("provider", "extractive")),
        llm_model=os.getenv("LLM_MODEL", llm.get("model", "local-extractive")),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_base_url=os.getenv("OPENAI_BASE_URL", llm.get("openai_base_url", "")),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", llm.get("ollama_base_url", "http://localhost:11434")),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", llm.get("temperature", 0.0))),
        max_context_chunks=int(os.getenv("MAX_CONTEXT_CHUNKS", llm.get("max_context_chunks", 5))),
        max_conversation_turns=int(os.getenv("MAX_CONVERSATION_TURNS", llm.get("max_conversation_turns", 4))),
        log_level=os.getenv("LOG_LEVEL", logging_cfg.get("level", "INFO")),
        enable_adaptive_retrieval=str(
            os.getenv("ENABLE_ADAPTIVE_RETRIEVAL", retrieval.get("enable_adaptive_retrieval", True))
        ).lower()
        in {"1", "true", "yes"},
        retrieval_mode=os.getenv(
            "RETRIEVAL_MODE",
            retrieval.get(
                "retrieval_mode",
                "adaptive" if retrieval.get("enable_adaptive_retrieval", True) else "fixed",
            ),
        ).lower(),
        score_normalization=os.getenv("SCORE_NORMALIZATION", retrieval.get("score_normalization", "minmax")).lower(),
        fixed_weights={
            "bm25": float((retrieval.get("fixed_weights") or {}).get("bm25", DEFAULT_FIXED_WEIGHTS["bm25"])),
            "dense": float((retrieval.get("fixed_weights") or {}).get("dense", DEFAULT_FIXED_WEIGHTS["dense"])),
        },
        adaptive_weights={
            query_type: {
                "bm25": float(
                    ((retrieval.get("adaptive_weights") or {}).get(query_type) or {}).get(
                        "bm25", DEFAULT_ADAPTIVE_WEIGHTS[query_type]["bm25"]
                    )
                ),
                "dense": float(
                    ((retrieval.get("adaptive_weights") or {}).get(query_type) or {}).get(
                        "dense", DEFAULT_ADAPTIVE_WEIGHTS[query_type]["dense"]
                    )
                ),
            }
            for query_type in ("keyword", "semantic", "mixed")
        },
        enable_query_decomposition=str(
            os.getenv("ENABLE_QUERY_DECOMPOSITION", verification_cfg.get("enable_query_decomposition", True))
        ).lower()
        in {"1", "true", "yes"},
        max_subqueries=int(os.getenv("MAX_SUBQUERIES", verification_cfg.get("max_subqueries", 4))),
        enable_answer_verification=str(
            os.getenv("ENABLE_ANSWER_VERIFICATION", verification_cfg.get("enable_answer_verification", True))
        ).lower()
        in {"1", "true", "yes"},
        verification_supported_threshold=float(
            os.getenv("VERIFICATION_SUPPORTED_THRESHOLD", verification_cfg.get("supported_threshold", 0.55))
        ),
        verification_partial_threshold=float(
            os.getenv("VERIFICATION_PARTIAL_THRESHOLD", verification_cfg.get("partial_threshold", 0.30))
        ),
        verification_min_support_ratio=float(
            os.getenv("VERIFICATION_MIN_SUPPORT_RATIO", verification_cfg.get("min_support_ratio", 0.60))
        ),
    )

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

from models import ChunkRecord


logger = logging.getLogger(__name__)
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"


class BaseReranker:
    model_name: str

    def rerank(self, question: str, items: list[tuple[ChunkRecord, float]]) -> list[tuple[ChunkRecord, float]]:
        return items


class IdentityReranker(BaseReranker):
    def __init__(self) -> None:
        self.model_name = "identity-reranker"


class CrossEncoderReranker(BaseReranker):
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder  # type: ignore

        resolved_model_name = model_name or DEFAULT_RERANKER_MODEL
        self.model_name = resolved_model_name
        self._model = CrossEncoder(resolved_model_name, local_files_only=True)

    def rerank(self, question: str, items: list[tuple[ChunkRecord, float]]) -> list[tuple[ChunkRecord, float]]:
        if not items:
            return items
        pairs = [(question, chunk.text) for chunk, _ in items]
        scores = self._model.predict(pairs)
        rescored = [(chunk, float(score)) for (chunk, _), score in zip(items, scores)]
        return sorted(rescored, key=lambda item: item[1], reverse=True)


def create_reranker(enabled: bool, model_name: str) -> BaseReranker:
    resolved_model_name = model_name or DEFAULT_RERANKER_MODEL
    if not enabled:
        return IdentityReranker()
    if importlib.util.find_spec("sentence_transformers") is None:
        logger.warning("Cross-encoder reranking requested but sentence-transformers is unavailable. Skipping reranking.")
        return IdentityReranker()
    cache_hint = resolved_model_name.replace("/", "--")
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    model_dir = hub_dir / f"models--{cache_hint}"
    if not model_dir.exists():
        logger.warning("Reranker model %s is not cached locally. Skipping reranking.", resolved_model_name)
        return IdentityReranker()
    try:
        return CrossEncoderReranker(resolved_model_name)
    except Exception as exc:
        logger.warning("Cross-encoder reranker could not be loaded locally (%s). Skipping reranking.", exc)
        return IdentityReranker()

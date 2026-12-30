from __future__ import annotations

import hashlib
import importlib.util
import logging
import time
from pathlib import Path
from typing import Iterable

import numpy as np


logger = logging.getLogger(__name__)
DEFAULT_SEMANTIC_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class BaseEmbedder:
    model_name: str
    dimension: int

    def encode(self, texts: Iterable[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class HashingFallbackEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = "hashing-fallback", dimension: int = 384) -> None:
        self.model_name = model_name
        self.dimension = dimension

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        vectors: list[np.ndarray] = []
        for text in texts:
            vector = np.zeros(self.dimension, dtype=np.float32)
            for token in text.lower().split():
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dimension
                sign = -1.0 if digest[4] % 2 else 1.0
                vector[idx] += sign
            norm = np.linalg.norm(vector)
            if norm:
                vector /= norm
            vectors.append(vector)
        return np.vstack(vectors) if vectors else np.zeros((0, self.dimension), dtype=np.float32)


class SentenceTransformerEmbedder(BaseEmbedder):
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        start = time.perf_counter()
        resolved_model_name = model_name or DEFAULT_SEMANTIC_MODEL
        self._model = SentenceTransformer(resolved_model_name, local_files_only=True)
        self.model_name = resolved_model_name
        self.dimension = int(self._model.get_sentence_embedding_dimension())
        logger.info("Loaded sentence-transformer model %s in %.2fs", resolved_model_name, time.perf_counter() - start)

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        embeddings = self._model.encode(list(texts), normalize_embeddings=True)
        return np.asarray(embeddings, dtype=np.float32)


def create_embedder(model_name: str) -> BaseEmbedder:
    resolved_model_name = model_name or DEFAULT_SEMANTIC_MODEL
    if importlib.util.find_spec("sentence_transformers") is None:
        logger.warning("sentence-transformers is not installed. Using hashing fallback embeddings.")
        return HashingFallbackEmbedder()
    cache_hint = resolved_model_name.replace("/", "--")
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    model_dir = hub_dir / f"models--{cache_hint}"
    if not model_dir.exists():
        logger.warning(
            "Embedding model %s is not cached locally. Using hashing fallback embeddings for offline runnability.",
            resolved_model_name,
        )
        return HashingFallbackEmbedder()
    try:
        return SentenceTransformerEmbedder(resolved_model_name)
    except Exception as exc:
        logger.warning(
            "sentence-transformers model could not be loaded locally (%s). Falling back to deterministic hashing embeddings.",
            exc,
        )
        return HashingFallbackEmbedder()

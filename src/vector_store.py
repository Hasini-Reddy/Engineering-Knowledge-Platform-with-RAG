from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np


logger = logging.getLogger(__name__)


class BaseVectorStore:
    def build(self, embeddings: np.ndarray) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def save(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def load(self) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[tuple[int, float]]:  # pragma: no cover
        raise NotImplementedError

    @property
    def backend_name(self) -> str:  # pragma: no cover - interface
        raise NotImplementedError


class NumpyVectorStore(BaseVectorStore):
    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.embeddings_path = self.index_dir / "embeddings.npy"
        self.meta_path = self.index_dir / "vector_store.json"
        self.embeddings: np.ndarray | None = None

    @property
    def backend_name(self) -> str:
        return "numpy"

    def build(self, embeddings: np.ndarray) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.embeddings = embeddings / norms

    def save(self) -> None:
        if self.embeddings is None:
            return
        np.save(self.embeddings_path, self.embeddings)
        self.meta_path.write_text(json.dumps({"backend": self.backend_name}, indent=2), encoding="utf-8")

    def load(self) -> bool:
        if not self.embeddings_path.exists():
            return False
        self.embeddings = np.load(self.embeddings_path)
        return True

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        if self.embeddings is None:
            raise RuntimeError("Vector store is not loaded.")
        query = query_embedding / (np.linalg.norm(query_embedding) or 1.0)
        scores = self.embeddings @ query
        indices = np.argsort(scores)[::-1][:top_k]
        return [(int(index), float(scores[index])) for index in indices]


class FaissVectorStore(NumpyVectorStore):
    def __init__(self, index_dir: Path) -> None:
        super().__init__(index_dir)
        self.faiss = None
        self.index = None
        try:
            import faiss  # type: ignore

            self.faiss = faiss
            self.index_path = self.index_dir / "faiss.index"
        except Exception:
            self.faiss = None
            self.index_path = self.index_dir / "faiss.index"

    @property
    def backend_name(self) -> str:
        return "faiss"

    def build(self, embeddings: np.ndarray) -> None:
        if self.faiss is None:
            raise RuntimeError("FAISS is not installed.")
        self.index_dir.mkdir(parents=True, exist_ok=True)
        normalized = embeddings / np.clip(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12, None)
        self.embeddings = normalized.astype("float32")
        dimension = self.embeddings.shape[1]
        self.index = self.faiss.IndexFlatIP(dimension)
        self.index.add(self.embeddings)

    def save(self) -> None:
        if self.faiss is None or self.index is None:
            return
        self.faiss.write_index(self.index, str(self.index_path))
        self.meta_path.write_text(json.dumps({"backend": self.backend_name}, indent=2), encoding="utf-8")

    def load(self) -> bool:
        if self.faiss is None or not self.index_path.exists():
            return False
        self.index = self.faiss.read_index(str(self.index_path))
        return True

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        if self.index is None:
            raise RuntimeError("FAISS index is not loaded.")
        query = (query_embedding / (np.linalg.norm(query_embedding) or 1.0)).astype("float32").reshape(1, -1)
        scores, indices = self.index.search(query, top_k)
        return [
            (int(index), float(score))
            for index, score in zip(indices[0].tolist(), scores[0].tolist())
            if index >= 0
        ]


def create_vector_store(index_dir: Path, preference: str = "auto") -> BaseVectorStore:
    order = ["faiss", "numpy"] if preference == "auto" else [preference, "numpy"]
    for name in order:
        if name == "faiss":
            store = FaissVectorStore(index_dir)
            if store.faiss is not None:
                logger.info("Using FAISS vector store.")
                return store
        if name == "numpy":
            logger.warning("FAISS unavailable; using numpy vector store fallback.")
            return NumpyVectorStore(index_dir)
    return NumpyVectorStore(index_dir)

from __future__ import annotations

import os


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"


def is_truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def main() -> None:
    from sentence_transformers import CrossEncoder, SentenceTransformer

    embedding_model = os.getenv("EMBEDDING_MODEL_NAME", DEFAULT_EMBEDDING_MODEL)
    reranker_model = os.getenv("RERANKER_MODEL_NAME", DEFAULT_RERANKER_MODEL)
    enable_reranking = is_truthy(os.getenv("ENABLE_RERANKING", "true"))

    print(f"Preloading embedding model: {embedding_model}")
    SentenceTransformer(embedding_model)

    if enable_reranking:
        print(f"Preloading reranker model: {reranker_model}")
        CrossEncoder(reranker_model)
    else:
        print("Skipping reranker preload because ENABLE_RERANKING is disabled.")


if __name__ == "__main__":
    main()

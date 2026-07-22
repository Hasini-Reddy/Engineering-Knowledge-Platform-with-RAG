from __future__ import annotations

import math
import re
from collections import Counter

from models import ChunkRecord


class LegacyTFIDFRetriever:
    def __init__(self, chunks: list[ChunkRecord]) -> None:
        self.chunks = chunks
        self.chunk_texts = [chunk.text for chunk in chunks]
        self.doc_tokens = [self._tokenize(text) for text in self.chunk_texts]
        self.doc_freq = self._build_document_frequency(self.doc_tokens)
        self.doc_vectors = [self._tfidf_vector(tokens) for tokens in self.doc_tokens]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z]{2,}", text.lower())

    @staticmethod
    def _build_document_frequency(doc_tokens: list[list[str]]) -> Counter:
        frequencies: Counter = Counter()
        for tokens in doc_tokens:
            frequencies.update(set(tokens))
        return frequencies

    def _tfidf_vector(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        total_terms = len(tokens) or 1
        vector: dict[str, float] = {}
        total_docs = len(self.doc_tokens)
        for token, count in counts.items():
            tf = count / total_terms
            idf = math.log((1 + total_docs) / (1 + self.doc_freq[token])) + 1
            vector[token] = tf * idf
        return vector

    @staticmethod
    def _cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
        if not left or not right:
            return 0.0
        intersection = set(left) & set(right)
        numerator = sum(left[token] * right[token] for token in intersection)
        left_norm = math.sqrt(sum(value * value for value in left.values()))
        right_norm = math.sqrt(sum(value * value for value in right.values()))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return numerator / (left_norm * right_norm)

    def search(self, query: str, top_k: int = 5) -> list[tuple[ChunkRecord, float]]:
        query_vector = self._tfidf_vector(self._tokenize(query))
        scored = [
            (chunk, self._cosine_similarity(query_vector, doc_vector))
            for chunk, doc_vector in zip(self.chunks, self.doc_vectors)
        ]
        return sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]

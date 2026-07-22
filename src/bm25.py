from __future__ import annotations

import math
import re
from collections import Counter

from models import ChunkRecord


class BM25Retriever:
    """Pure-Python BM25 retriever for lightweight keyword search."""

    def __init__(self, chunks: list[ChunkRecord], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [self._tokenize(chunk.text) for chunk in chunks]
        self.doc_freq = self._build_document_frequency(self.doc_tokens)
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avg_doc_length = sum(self.doc_lengths) / max(len(self.doc_lengths), 1)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9]{2,}", text.lower())

    @staticmethod
    def _build_document_frequency(doc_tokens: list[list[str]]) -> Counter:
        frequencies: Counter = Counter()
        for tokens in doc_tokens:
            frequencies.update(set(tokens))
        return frequencies

    def _idf(self, token: str) -> float:
        total_docs = len(self.doc_tokens)
        doc_freq = self.doc_freq.get(token, 0)
        return math.log(1 + ((total_docs - doc_freq + 0.5) / (doc_freq + 0.5)))

    def search(self, query: str, top_k: int = 5) -> list[tuple[ChunkRecord, float]]:
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scored: list[tuple[ChunkRecord, float]] = []
        for chunk, tokens, doc_length in zip(self.chunks, self.doc_tokens, self.doc_lengths):
            counts = Counter(tokens)
            score = 0.0
            for token in query_tokens:
                frequency = counts.get(token, 0)
                if frequency == 0:
                    continue
                numerator = frequency * (self.k1 + 1)
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * (doc_length / max(self.avg_doc_length, 1.0))
                )
                score += self._idf(token) * (numerator / denominator)
            scored.append((chunk, score))

        ranked = sorted(scored, key=lambda item: item[1], reverse=True)
        return [item for item in ranked[:top_k] if item[1] > 0]

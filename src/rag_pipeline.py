from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path


PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
CHUNK_FILE = PROCESSED_DIR / "chunks.json"


class EngineeringRAG:
    def __init__(self) -> None:
        if not CHUNK_FILE.exists():
            raise FileNotFoundError("Chunk file not found. Run ingestion first.")

        self.chunks = json.loads(CHUNK_FILE.read_text(encoding="utf-8"))
        self.chunk_texts = [chunk["text"] for chunk in self.chunks]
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

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        query_vector = self._tfidf_vector(self._tokenize(query))
        scored_indices = [
            (index, self._cosine_similarity(query_vector, doc_vector))
            for index, doc_vector in enumerate(self.doc_vectors)
        ]
        ranked_indices = [index for index, _ in sorted(scored_indices, key=lambda item: item[1], reverse=True)[:top_k]]
        results = []
        for index in ranked_indices:
            chunk = self.chunks[index].copy()
            chunk["score"] = float(self._cosine_similarity(query_vector, self.doc_vectors[index]))
            results.append(chunk)
        return results

    def _best_sentences(self, query: str, matches: list[dict], limit: int = 2) -> list[str]:
        query_terms = set(self._tokenize(query))
        candidates: list[tuple[int, float, str]] = []
        for match in matches:
            sentences = re.split(r"(?<=[.!?])\s+", match["text"].replace("\n", " "))
            for sentence in sentences:
                clean = sentence.strip()
                if len(clean) < 40:
                    continue
                overlap = len(query_terms & set(self._tokenize(clean)))
                candidates.append((overlap, match["score"], clean))

        ranked = sorted(candidates, key=lambda item: (item[0], item[1], len(item[2])), reverse=True)
        selected: list[str] = []
        seen = set()
        for _, _, sentence in ranked:
            if sentence in seen:
                continue
            selected.append(sentence)
            seen.add(sentence)
            if len(selected) == limit:
                break
        return selected

    def answer(self, query: str, top_k: int = 3) -> dict:
        matches = self.retrieve(query, top_k=top_k)
        if not matches:
            return {"answer": "No supporting documents were found.", "citations": []}

        evidence = self._best_sentences(query, matches)
        if not evidence:
            evidence = [match["text"][:180].strip() for match in matches[:2]]

        answer = (
            "Based on the retrieved engineering records, "
            + " ".join(evidence[:2])
            + " The recommendation is to validate the event against command-response timing, "
            + "disturbance markers, and historical incident patterns before drafting a final conclusion."
        )

        citations = [
            {
                "chunk_id": match["chunk_id"],
                "source": match["source"],
                "score": round(match["score"], 4),
            }
            for match in matches
        ]
        return {"answer": answer, "citations": citations}

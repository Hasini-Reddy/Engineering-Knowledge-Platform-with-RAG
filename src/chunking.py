from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RecursiveChunker:
    chunk_size: int
    chunk_overlap: int
    separators: list[str]

    def split_text(self, text: str) -> list[str]:
        normalized = text.replace("\r", "\n").strip()
        if not normalized:
            return []
        parts = self._split_recursive(normalized, self.separators)
        return self._merge_with_overlap(parts)

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text.strip()]
        if not separators:
            return self._hard_split(text)

        separator = separators[0]
        if separator and separator in text:
            pieces = [piece.strip() for piece in text.split(separator) if piece.strip()]
            results: list[str] = []
            for piece in pieces:
                if len(piece) <= self.chunk_size:
                    results.append(piece)
                else:
                    results.extend(self._split_recursive(piece, separators[1:]))
            return results
        return self._split_recursive(text, separators[1:])

    def _hard_split(self, text: str) -> list[str]:
        words = text.split()
        chunks: list[str] = []
        current: list[str] = []
        for word in words:
            proposal = " ".join(current + [word]).strip()
            if len(proposal) > self.chunk_size and current:
                chunks.append(" ".join(current))
                current = [word]
            else:
                current.append(word)
        if current:
            chunks.append(" ".join(current))
        return chunks

    def _merge_with_overlap(self, segments: list[str]) -> list[str]:
        merged: list[str] = []
        current = ""
        for segment in segments:
            candidate = segment if not current else f"{current}\n\n{segment}"
            if len(candidate) <= self.chunk_size:
                current = candidate
                continue
            if current:
                merged.append(current.strip())
            current = segment
        if current:
            merged.append(current.strip())

        if self.chunk_overlap <= 0:
            return merged

        overlapped: list[str] = []
        for idx, chunk in enumerate(merged):
            if idx == 0:
                overlapped.append(chunk)
                continue
            overlap_source = merged[idx - 1]
            overlap_text = overlap_source[-self.chunk_overlap :]
            overlapped.append(f"{overlap_text}\n{chunk}".strip())
        return overlapped

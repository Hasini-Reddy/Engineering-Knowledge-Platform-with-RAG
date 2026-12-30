from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any


_NUMBERED_SPLIT_RE = re.compile(r"(?:^|\s+)\d+[.)]\s+")
_SEMICOLON_SPLIT_RE = re.compile(r"\s*;\s*")
_SOFT_CLAUSE_SPLIT_RE = re.compile(r"\s*(?:,\s*and also\s+|,\s*and\s+|,\s*while\s+|\s+as well as\s+|\s+along with\s+|\s+plus\s+)\s*", re.IGNORECASE)
_AND_SPLIT_RE = re.compile(r"\s+and\s+", re.IGNORECASE)
_COMPARE_PATTERNS = (
    re.compile(
        r"^(?:compare|contrast)\s+(.+?)\s+(?:and|with|vs\.?|versus)\s+(.+?)\s*[?.!]*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:what\s+(?:is|are)\s+the\s+differences?\s+between)\s+(.+?)\s+and\s+(.+?)\s*[?.!]*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:how\s+(?:do|does|can)\s+(?:engineers|analysts|we|you)\s+distinguish)\s+(.+?)\s+from\s+(.+?)\s*[?.!]*$",
        re.IGNORECASE,
    ),
)
_WORD_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "about", "that", "this", "these", "those", "it", "its", "or", "and",
    "do", "does", "did", "can", "could", "should", "would", "may", "might",
    "what", "how", "why", "when", "where", "which", "who",
}
_CLAUSE_ACTION_WORDS = {
    "what", "how", "why", "when", "where", "which", "explain", "describe",
    "compare", "contrast", "list", "identify", "check", "verify", "validate",
    "mitigate", "prevent", "cause", "causes", "affect", "affects", "measure",
    "report", "indicate", "indicates", "include", "includes", "does", "do", "is", "are",
}


@dataclass(frozen=True)
class QueryDecomposition:
    original_query: str
    is_complex: bool
    subqueries: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_query": self.original_query,
            "is_complex": self.is_complex,
            "subqueries": list(self.subqueries),
            "reasons": list(self.reasons),
        }


def _clean_part(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip(" ,;:-\t\n")
    cleaned = re.sub(r"^(?:and|or|also|then)\s+", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


def _content_words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text) if w.lower() not in _STOPWORDS]


def _dedupe_parts(parts: list[str], max_subqueries: int) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for part in parts:
        cleaned = _clean_part(part)
        if not cleaned or len(_content_words(cleaned)) < 1:
            continue
        key = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(cleaned)
        if len(unique) >= max_subqueries:
            break
    return unique


def decompose_query(query: str, max_subqueries: int = 4) -> QueryDecomposition:
    """Decompose complex multi-part questions into smaller independent subqueries.

    Uses lightweight deterministic rules so decomposition stays zero-cost and works offline.
    Simple queries return ``[query]`` with ``is_complex=False``.
    """

    cleaned = re.sub(r"\s+", " ", (query or "")).strip()
    if not cleaned:
        return QueryDecomposition(original_query="", is_complex=False, subqueries=[], reasons=["empty_query"])

    limit = max(1, int(max_subqueries))
    if limit == 1:
        return QueryDecomposition(original_query=cleaned, is_complex=False, subqueries=[cleaned], reasons=["limit_one"])

    # 1. Multiple explicit question sentences (e.g. "What is X? How does Y work?")
    if cleaned.count("?") >= 2:
        raw_parts = [f"{p.strip()}?" for p in cleaned.split("?") if p.strip()]
        subqueries = _dedupe_parts(raw_parts, limit)
        if len(subqueries) >= 2:
            return QueryDecomposition(
                original_query=cleaned,
                is_complex=True,
                subqueries=subqueries,
                reasons=["multiple_questions"],
            )

    # 2. Numbered lists (e.g. "1) ... 2) ...")
    if len(_NUMBERED_SPLIT_RE.findall(cleaned)) >= 2:
        raw_parts = [p for p in _NUMBERED_SPLIT_RE.split(cleaned) if p.strip()]
        subqueries = _dedupe_parts(raw_parts, limit)
        if len(subqueries) >= 2:
            return QueryDecomposition(
                original_query=cleaned,
                is_complex=True,
                subqueries=subqueries,
                reasons=["numbered_parts"],
            )

    # 3. Semicolon-separated parts
    if ";" in cleaned:
        raw_parts = [p for p in _SEMICOLON_SPLIT_RE.split(cleaned) if p.strip()]
        subqueries = _dedupe_parts(raw_parts, limit)
        if len(subqueries) >= 2:
            return QueryDecomposition(
                original_query=cleaned,
                is_complex=True,
                subqueries=subqueries,
                reasons=["semicolon_parts"],
            )

    # 4. Comparison / contrast / difference-between patterns
    for pattern in _COMPARE_PATTERNS:
        match = pattern.match(cleaned)
        if match:
            left = _clean_part(match.group(1))
            right = _clean_part(match.group(2))
            if _content_words(left) and _content_words(right):
                subqueries = _dedupe_parts([left, right], limit)
                if len(subqueries) >= 2:
                    return QueryDecomposition(
                        original_query=cleaned,
                        is_complex=True,
                        subqueries=subqueries,
                        reasons=["comparison_query"],
                    )

    # 5. Soft multi-clause conjunctions ("as well as", "along with", ", and", ", while", "plus")
    soft_parts = _SOFT_CLAUSE_SPLIT_RE.split(cleaned)
    if len(soft_parts) >= 2 and all(len(_content_words(p)) >= 2 for p in soft_parts):
        subqueries = _dedupe_parts(soft_parts, limit)
        if len(subqueries) >= 2:
            return QueryDecomposition(
                original_query=cleaned,
                is_complex=True,
                subqueries=subqueries,
                reasons=["multi_clause_conjunction"],
            )

    # 6. Plain "and" split only when both clauses are substantial (avoids splitting "command and control")
    and_parts = _AND_SPLIT_RE.split(cleaned)
    if len(and_parts) >= 2:
        has_substantive_clauses = all(len(_WORD_RE.findall(p)) >= 3 for p in and_parts)
        has_action_split = all(
            any(tok.lower() in _CLAUSE_ACTION_WORDS for tok in _WORD_RE.findall(p))
            and len(_content_words(p)) >= 2
            for p in and_parts
        )
        if (has_substantive_clauses or has_action_split) and all(len(_content_words(p)) >= 2 for p in and_parts):
            subqueries = _dedupe_parts(and_parts, limit)
            if len(subqueries) >= 2:
                return QueryDecomposition(
                    original_query=cleaned,
                    is_complex=True,
                    subqueries=subqueries,
                    reasons=["compound_and_query"],
                )

    return QueryDecomposition(
        original_query=cleaned,
        is_complex=False,
        subqueries=[cleaned],
        reasons=["single_focused_query"],
    )


def _effective_score(item: dict[str, Any]) -> float:
    return float(item.get("reranker_score", item.get("fused_score", 0.0)))


def merge_subquery_evidence(
    per_subquery_results: list[tuple[str, list[dict[str, Any]]]],
    top_k: int,
) -> list[dict[str, Any]]:
    """Merge ranked chunks from multiple subqueries while preserving metadata and coverage.

    Guarantees:
    - Deduplicates by ``chunk.chunk_id`` while preserving ``document_id``, ``source_filename``,
      ``chunk_id``, and ``page_number``.
    - Records ``matched_subqueries`` and ``subquery_coverage`` on every merged item.
    - Reserves the highest-ranked unique chunk for each subquery first (round-robin) so no
      subquery is starved out of ``top_k``, then fills remaining slots by score.
    """

    if not per_subquery_results:
        return []

    total_subqueries = max(len(per_subquery_results), 1)
    merged_by_id: dict[str, dict[str, Any]] = {}
    ordered_ids_by_subquery: list[list[str]] = []

    for subquery, items in per_subquery_results:
        ids_for_subquery: list[str] = []
        for item in items:
            chunk = item["chunk"]
            chunk_id = chunk.chunk_id
            ids_for_subquery.append(chunk_id)

            if chunk_id not in merged_by_id:
                copied = dict(item)
                copied["matched_subqueries"] = [subquery]
                merged_by_id[chunk_id] = copied
            else:
                existing = merged_by_id[chunk_id]
                if subquery not in existing["matched_subqueries"]:
                    existing["matched_subqueries"].append(subquery)
                # Keep the score metadata from the subquery where this chunk ranked strongest.
                if _effective_score(item) > _effective_score(existing):
                    matched = list(existing["matched_subqueries"])
                    replacement = dict(item)
                    replacement["matched_subqueries"] = matched
                    merged_by_id[chunk_id] = replacement
        ordered_ids_by_subquery.append(ids_for_subquery)

    for entry in merged_by_id.values():
        entry["subquery_coverage"] = round(len(entry["matched_subqueries"]) / total_subqueries, 4)

    # First pass: reserve the top unseen chunk from each subquery to preserve multi-part coverage.
    selected_ids: list[str] = []
    seen_selected: set[str] = set()
    for ids in ordered_ids_by_subquery:
        for chunk_id in ids:
            if chunk_id not in seen_selected:
                selected_ids.append(chunk_id)
                seen_selected.add(chunk_id)
                break
        if len(selected_ids) >= top_k:
            break

    # Second pass: fill remaining slots by highest score, breaking ties by subquery coverage.
    remaining = sorted(
        (entry for cid, entry in merged_by_id.items() if cid not in seen_selected),
        key=lambda item: (
            _effective_score(item),
            item.get("subquery_coverage", 0.0),
            item["chunk"].chunk_id,
        ),
        reverse=True,
    )
    for entry in remaining:
        if len(selected_ids) >= top_k:
            break
        selected_ids.append(entry["chunk"].chunk_id)

    final_items = [merged_by_id[cid] for cid in selected_ids]
    return sorted(
        final_items,
        key=lambda item: (
            _effective_score(item),
            item.get("subquery_coverage", 0.0),
            item["chunk"].chunk_id,
        ),
        reverse=True,
    )[:top_k]

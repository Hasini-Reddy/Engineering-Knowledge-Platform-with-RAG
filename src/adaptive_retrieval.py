from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from models import ChunkRecord


VALID_RETRIEVAL_MODES = ("legacy_rrf", "fixed", "adaptive")
VALID_NORMALIZATION_METHODS = ("minmax", "max")
DEFAULT_FIXED_WEIGHTS = {"bm25": 0.5, "dense": 0.5}
DEFAULT_ADAPTIVE_WEIGHTS = {
    "keyword": {"bm25": 0.7, "dense": 0.3},
    "semantic": {"bm25": 0.3, "dense": 0.7},
    "mixed": {"bm25": 0.5, "dense": 0.5},
}

_QUOTED_PHRASE_RE = re.compile(r'(["\'])(?:(?=(\\?))\2.)*?\1')
_CODE_IDENTIFIER_RE = re.compile(
    r"\b(?:[A-Z]{2,}(?:[-_/][A-Z0-9]+)+|[A-Za-z]+\d+[A-Za-z0-9._-]*|\d+[A-Za-z]+(?:[-_/]\d+)?|v\d+(?:\.\d+)+)\b"
)
_FILENAME_RE = re.compile(r"\b[\w.-]+\.(?:pdf|txt|json|csv|md|yaml|yml)\b", re.IGNORECASE)
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")
_UNDERSCORE_TOKEN_RE = re.compile(r"\b[a-zA-Z0-9]+_[a-zA-Z0-9_]+\b")
_WORD_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*")

_SEMANTIC_PHRASES = (
    "how do",
    "how does",
    "how should",
    "how can",
    "how is",
    "how are",
    "why does",
    "why do",
    "why is",
    "why are",
    "difference between",
    "what indicates",
    "what conditions",
    "what does the",
    "what are the",
    "what data should",
    "when should",
    "where are",
    "which incident",
    "which document",
    "which event",
    "which notes",
    "which record",
    "distinguish",
    "compare",
    "explain",
    "describe",
    "summarize",
    "summarise",
    "recommend",
    "relationship",
    "overview",
    "concept",
    "meaning",
    "implications",
    "reason",
)


@dataclass(frozen=True)
class QueryClassification:
    query_type: str  # "keyword" | "semantic" | "mixed"
    keyword_score: int
    semantic_score: int
    reasons: list[str] = field(default_factory=list)
    features: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WeightProfile:
    bm25_weight: float
    dense_weight: float


def classify_query(query: str) -> QueryClassification:
    """Classify a raw user query as keyword, semantic, or mixed using lightweight heuristics."""

    cleaned = (query or "").strip()
    if not cleaned:
        return QueryClassification(
            query_type="mixed",
            keyword_score=0,
            semantic_score=0,
            reasons=["empty_query"],
            features={"token_count": 0},
        )

    lowered = cleaned.lower()
    tokens = _WORD_RE.findall(cleaned)
    token_count = len(tokens)

    quoted_phrases = [m.group(0) for m in _QUOTED_PHRASE_RE.finditer(cleaned) if len(m.group(0)) >= 4]
    code_identifiers = _CODE_IDENTIFIER_RE.findall(cleaned)
    filenames = _FILENAME_RE.findall(cleaned)
    acronyms = [tok for tok in _ACRONYM_RE.findall(cleaned) if tok not in {"OR", "AND", "NOT"}]
    underscore_tokens = _UNDERSCORE_TOKEN_RE.findall(cleaned)
    matched_semantic_phrases = [phrase for phrase in _SEMANTIC_PHRASES if phrase in lowered]

    keyword_score = 0
    semantic_score = 0
    reasons: list[str] = []

    if quoted_phrases:
        keyword_score += 2
        reasons.append("quoted_phrase")
    if code_identifiers:
        keyword_score += 2
        reasons.append("code_or_identifier")
    if filenames:
        keyword_score += 2
        reasons.append("filename_reference")
    if underscore_tokens:
        keyword_score += 2
        reasons.append("underscore_identifier")
    if acronyms:
        keyword_score += 1
        if len(acronyms) >= 2:
            keyword_score += 1
        reasons.append("acronym")

    if matched_semantic_phrases:
        semantic_score += 2
        if len(matched_semantic_phrases) >= 2:
            semantic_score += 1
        reasons.append("semantic_phrase")
    if lowered.startswith(("why ", "how ", "explain ", "describe ", "compare ", "summarize ")):
        semantic_score += 1
        reasons.append("conceptual_lead")
    if token_count >= 6 and not quoted_phrases and not filenames:
        semantic_score += 1
        reasons.append("long_natural_language_query")

    if token_count <= 3 and not matched_semantic_phrases:
        keyword_score += 2
        reasons.append("short_lookup_query")

    if keyword_score >= 2 and semantic_score >= 2:
        query_type = "mixed"
    elif keyword_score > semantic_score:
        query_type = "keyword"
    elif semantic_score > keyword_score:
        query_type = "semantic"
    else:
        query_type = "mixed"

    return QueryClassification(
        query_type=query_type,
        keyword_score=keyword_score,
        semantic_score=semantic_score,
        reasons=reasons,
        features={
            "token_count": token_count,
            "quoted_phrases": len(quoted_phrases),
            "code_identifiers": code_identifiers,
            "filenames": filenames,
            "acronyms": acronyms,
            "underscore_tokens": underscore_tokens,
            "semantic_phrases": matched_semantic_phrases,
        },
    )


def _normalize_weight_pair(bm25_weight: float, dense_weight: float) -> WeightProfile:
    bm25_val = max(0.0, float(bm25_weight))
    dense_val = max(0.0, float(dense_weight))
    total = bm25_val + dense_val
    if total <= 0.0:
        return WeightProfile(bm25_weight=0.5, dense_weight=0.5)
    return WeightProfile(bm25_weight=bm25_val / total, dense_weight=dense_val / total)


def select_weights(
    classification: QueryClassification,
    *,
    mode: str = "adaptive",
    fixed_weights: dict[str, float] | None = None,
    adaptive_weights: dict[str, dict[str, float]] | None = None,
) -> WeightProfile:
    """Select normalized (bm25, dense) weights for fixed or adaptive retrieval."""

    if mode not in VALID_RETRIEVAL_MODES:
        raise ValueError(f"Unsupported retrieval mode '{mode}'. Expected one of {VALID_RETRIEVAL_MODES}.")

    if mode == "fixed":
        cfg = fixed_weights or DEFAULT_FIXED_WEIGHTS
        return _normalize_weight_pair(cfg.get("bm25", 0.5), cfg.get("dense", 0.5))

    if mode == "legacy_rrf":
        # RRF uses unweighted reciprocal rank fusion; weights are not applied.
        return WeightProfile(bm25_weight=0.5, dense_weight=0.5)

    weight_table = adaptive_weights or DEFAULT_ADAPTIVE_WEIGHTS
    profile = weight_table.get(classification.query_type) or DEFAULT_ADAPTIVE_WEIGHTS.get(
        classification.query_type, DEFAULT_FIXED_WEIGHTS
    )
    return _normalize_weight_pair(profile.get("bm25", 0.5), profile.get("dense", 0.5))


def normalize_scores(score_map: dict[str, float], method: str = "minmax") -> dict[str, float]:
    """Normalize a dictionary of raw retrieval scores into [0.0, 1.0].

    Edge-case handling:
    - Empty input returns {}.
    - Single entry or all identical entries map to 1.0 when score > 0, else 0.0.
    - For ``minmax``, negative values (e.g., cosine similarities) scale linearly into [0.0, 1.0].
    - For ``max``, negative values are clamped to 0.0 and divided by the positive maximum.
    """

    if method not in VALID_NORMALIZATION_METHODS:
        raise ValueError(f"Unsupported normalization method '{method}'. Expected one of {VALID_NORMALIZATION_METHODS}.")
    if not score_map:
        return {}

    values = [float(v) for v in score_map.values()]
    min_val = min(values)
    max_val = max(values)

    if method == "minmax":
        spread = max_val - min_val
        if spread <= 1e-12:
            uniform = 1.0 if max_val > 0.0 else 0.0
            return {key: uniform for key in score_map}
        return {key: (float(val) - min_val) / spread for key, val in score_map.items()}

    # method == "max"
    if max_val <= 0.0:
        return {key: 0.0 for key in score_map}
    return {key: max(0.0, float(val)) / max_val for key, val in score_map.items()}


def fuse_scores(
    dense_results: list[tuple[ChunkRecord, float]],
    bm25_results: list[tuple[ChunkRecord, float]],
    weights: WeightProfile,
    *,
    normalization_method: str = "minmax",
    query_type: str = "mixed",
    retrieval_mode: str = "adaptive",
) -> list[dict[str, Any]]:
    """Normalize dense and BM25 scores and combine them via weighted linear fusion."""

    chunk_lookup: dict[str, ChunkRecord] = {}
    raw_dense: dict[str, float] = {}
    raw_bm25: dict[str, float] = {}

    for chunk, score in dense_results:
        chunk_lookup[chunk.chunk_id] = chunk
        raw_dense[chunk.chunk_id] = float(score)

    for chunk, score in bm25_results:
        chunk_lookup[chunk.chunk_id] = chunk
        raw_bm25[chunk.chunk_id] = float(score)

    norm_dense = normalize_scores(raw_dense, method=normalization_method)
    norm_bm25 = normalize_scores(raw_bm25, method=normalization_method)

    combined: list[dict[str, Any]] = []
    for chunk_id, chunk in chunk_lookup.items():
        d_raw = raw_dense.get(chunk_id, 0.0)
        b_raw = raw_bm25.get(chunk_id, 0.0)
        d_norm = norm_dense.get(chunk_id, 0.0)
        b_norm = norm_bm25.get(chunk_id, 0.0)
        fused = (weights.dense_weight * d_norm) + (weights.bm25_weight * b_norm)
        combined.append(
            {
                "chunk": chunk,
                "dense_score": float(d_raw),
                "bm25_score": float(b_raw),
                "normalized_dense_score": float(d_norm),
                "normalized_bm25_score": float(b_norm),
                "dense_weight": float(weights.dense_weight),
                "bm25_weight": float(weights.bm25_weight),
                "query_type": query_type,
                "retrieval_mode": retrieval_mode,
                "fused_score": float(fused),
            }
        )

    return sorted(
        combined,
        key=lambda item: (
            item["fused_score"],
            item["normalized_dense_score"] + item["normalized_bm25_score"],
            item["dense_score"] + item["bm25_score"],
            item["chunk"].chunk_id,
        ),
        reverse=True,
    )

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any

from models import ChunkRecord


_CITATION_RE = re.compile(r"\[(\d+)\]")
_ABBREVIATION_PROTECT_RE = re.compile(r"\b(?:e\.g|i\.e|vs|fig|eq|no|sec|dr|mr|mrs|ms|prof|al|inc|ltd)\.", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WORD_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_CODE_RE = re.compile(r"\b(?:[A-Z]{2,}(?:[-_/][A-Z0-9]+)+|[A-Za-z]+\d+[A-Za-z0-9._-]*)\b")
_BOILERPLATE_PREFIX_RE = re.compile(
    r"^(?:based (?:only )?on the retrieved evidence(?: and the conversation context)?,\s*)",
    re.IGNORECASE,
)
_REFUSAL_PHRASES = (
    "could not find evidence",
    "could not find enough grounded context",
    "not supported by the context",
    "no supporting evidence",
    "insufficient evidence",
    "not mentioned in the provided",
    "cannot answer from the retrieved",
)
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "about", "that", "this", "these", "those", "it", "its", "or", "and",
    "but", "if", "then", "than", "so", "such", "also", "only", "very",
    "has", "have", "had", "do", "does", "did", "will", "would", "can",
    "could", "should", "may", "might", "must", "we", "you", "they", "their",
    "based", "retrieved", "evidence", "context", "conversation", "according",
}


@dataclass
class ClaimVerification:
    claim: str
    status: str  # "supported" | "partially_supported" | "unsupported"
    support_score: float
    cited_indices: list[int] = field(default_factory=list)
    valid_citations: list[int] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    supporting_chunk_ids: list[str] = field(default_factory=list)
    supporting_sources: list[dict[str, Any]] = field(default_factory=list)
    citation_supported: bool | None = None
    unmatched_numbers_or_codes: list[str] = field(default_factory=list)
    issue_type: str = "none"  # "none" | "invalid_citation" | "unsupported" | "unmatched_literal" | "weak_citation_overlap"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CitationValidation:
    total_citations_found: int
    valid_citations: list[int]
    invalid_citations: list[int]
    uncited_retrieved_indices: list[int]
    all_citations_valid: bool
    citation_details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationResult:
    is_grounded: bool
    insufficient_evidence: bool
    warning: str | None
    supported_claim_count: int
    partially_supported_claim_count: int
    unsupported_claim_count: int
    total_claims: int
    support_ratio: float
    claims: list[dict[str, Any]]
    citation_validation: dict[str, Any]
    method: str = "heuristic_lexical_evidence_overlap"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _content_tokens(text: str) -> set[str]:
    tokens = set()
    for word in _WORD_RE.findall(text.lower()):
        if len(word) < 2 or word in _STOPWORDS:
            continue
        tokens.add(word)
        if "-" in word:
            tokens.update(part for part in word.split("-") if len(part) >= 2 and part not in _STOPWORDS)
        if "_" in word:
            tokens.update(part for part in word.split("_") if len(part) >= 2 and part not in _STOPWORDS)
    return tokens


def _token_bigrams(text: str) -> set[tuple[str, str]]:
    words = [w.lower() for w in _WORD_RE.findall(text) if len(w) >= 2 and w.lower() not in _STOPWORDS]
    return set(zip(words, words[1:])) if len(words) >= 2 else set()


def _extract_factual_literals(text: str) -> tuple[set[str], set[str]]:
    cleaned = _CITATION_RE.sub("", text)
    codes = {c.lower() for c in _CODE_RE.findall(cleaned)}
    # Exclude numbers that appear solely inside already-extracted alphanumeric codes.
    numbers = {n for n in _NUMBER_RE.findall(cleaned) if not any(n in code for code in codes)}
    return numbers, codes


def _is_refusal_sentence(sentence: str) -> bool:
    lowered = sentence.lower()
    return any(phrase in lowered for phrase in _REFUSAL_PHRASES)


def extract_claims(answer: str) -> list[str]:
    """Split a generated answer into individual verifiable claim sentences."""

    raw = re.sub(r"\s+", " ", (answer or "")).strip()
    if not raw:
        return []

    protected = _ABBREVIATION_PROTECT_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), raw)
    # Keep decimal numbers intact during sentence splitting.
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    # Keep inline filenames like "manual.txt" or "spec.pdf" intact.
    protected = re.sub(r"([a-zA-Z0-9_-])\.(pdf|txt|json|csv|md)\b", r"\1<DOT>\2", protected, flags=re.IGNORECASE)

    parts = _SENTENCE_SPLIT_RE.split(protected)
    claims: list[str] = []
    for part in parts:
        restored = part.replace("<DOT>", ".").strip()
        restored = _BOILERPLATE_PREFIX_RE.sub("", restored).strip()
        if not restored:
            continue
        # If a standalone trailing citation got split off (rare), attach it to previous claim.
        if re.fullmatch(r"(?:\[\d+\]\s*)+[.!?]?", restored) and claims:
            claims[-1] = f"{claims[-1]} {restored}".strip()
            continue
        if len(_content_tokens(_CITATION_RE.sub("", restored))) == 0 and not _is_refusal_sentence(restored):
            continue
        claims.append(restored)
    return claims


def validate_citations(answer: str, retrieved_chunks: list[ChunkRecord]) -> CitationValidation:
    """Validate every [n] citation marker in the answer against actual retrieved chunks."""

    found = [int(match) for match in _CITATION_RE.findall(answer or "")]
    max_index = len(retrieved_chunks)

    valid_unique: list[int] = []
    invalid_unique: list[int] = []
    details: list[dict[str, Any]] = []
    seen_detail: set[int] = set()

    for idx in found:
        is_valid = 1 <= idx <= max_index
        if is_valid:
            if idx not in valid_unique:
                valid_unique.append(idx)
        else:
            if idx not in invalid_unique:
                invalid_unique.append(idx)

        if idx not in seen_detail:
            seen_detail.add(idx)
            if is_valid:
                chunk = retrieved_chunks[idx - 1]
                details.append(
                    {
                        "citation_number": idx,
                        "valid": True,
                        "chunk_id": chunk.chunk_id,
                        "document_id": chunk.document_id,
                        "source": chunk.source_filename,
                        "page_number": chunk.page_number,
                    }
                )
            else:
                details.append(
                    {
                        "citation_number": idx,
                        "valid": False,
                        "chunk_id": None,
                        "document_id": None,
                        "source": None,
                        "page_number": None,
                    }
                )

    valid_set = set(valid_unique)
    uncited = [idx for idx in range(1, max_index + 1) if idx not in valid_set]

    return CitationValidation(
        total_citations_found=len(found),
        valid_citations=valid_unique,
        invalid_citations=invalid_unique,
        uncited_retrieved_indices=uncited,
        all_citations_valid=len(invalid_unique) == 0,
        citation_details=details,
    )


def _score_claim_against_text(claim_text: str, evidence_text: str) -> tuple[float, list[str]]:
    claim_tokens = _content_tokens(claim_text)
    if not claim_tokens:
        return 0.0, []

    evidence_tokens = _content_tokens(evidence_text)
    overlap = claim_tokens & evidence_tokens
    coverage = len(overlap) / len(claim_tokens)

    claim_bigrams = _token_bigrams(claim_text)
    bigram_bonus = 0.0
    if claim_bigrams:
        evidence_bigrams = _token_bigrams(evidence_text)
        bigram_bonus = 0.1 * (len(claim_bigrams & evidence_bigrams) / len(claim_bigrams))

    claim_numbers, claim_codes = _extract_factual_literals(claim_text)
    evidence_numbers, evidence_codes = _extract_factual_literals(evidence_text)
    evidence_lower = evidence_text.lower()

    unmatched: list[str] = []
    for code in sorted(claim_codes):
        if code not in evidence_codes and code not in evidence_lower:
            unmatched.append(code)
    for num in sorted(claim_numbers):
        if num not in evidence_numbers and not re.search(rf"\b{re.escape(num)}\b", evidence_text):
            unmatched.append(num)

    score = min(1.0, coverage + bigram_bonus)
    if unmatched:
        # Penalize claims introducing numbers or technical codes absent from the evidence.
        score = min(score, 0.45)
    return round(score, 4), unmatched


def verify_answer(
    answer: str,
    retrieved_chunks: list[ChunkRecord],
    *,
    supported_threshold: float = 0.55,
    partial_threshold: float = 0.30,
    min_support_ratio: float = 0.60,
) -> VerificationResult:
    """Verify individual answer claims and citation markers against retrieved evidence chunks.

    Note: uses deterministic lexical, bigram, and numeric/code overlap checks (zero external APIs).
    Reported ``support_ratio`` measures heuristic evidence overlap, not ground-truth factual accuracy.
    """

    citation_validation = validate_citations(answer, retrieved_chunks)
    raw_claims = extract_claims(answer)

    if not retrieved_chunks:
        warning = "Insufficient evidence: no chunks were retrieved from the indexed corpus."
        return VerificationResult(
            is_grounded=False,
            insufficient_evidence=True,
            warning=warning,
            supported_claim_count=0,
            partially_supported_claim_count=0,
            unsupported_claim_count=0,
            total_claims=0,
            support_ratio=0.0,
            claims=[],
            citation_validation=citation_validation.to_dict(),
        )

    verifiable_claims = [c for c in raw_claims if not _is_refusal_sentence(c)]
    has_refusal = len(verifiable_claims) < len(raw_claims)

    if not verifiable_claims:
        warning = (
            "Insufficient evidence: the answer indicates the retrieved context does not support a response."
            if has_refusal
            else "Insufficient evidence: no verifiable claims were found in the generated answer."
        )
        return VerificationResult(
            is_grounded=False,
            insufficient_evidence=True,
            warning=warning,
            supported_claim_count=0,
            partially_supported_claim_count=0,
            unsupported_claim_count=0,
            total_claims=0,
            support_ratio=0.0,
            claims=[],
            citation_validation=citation_validation.to_dict(),
        )

    claim_results: list[ClaimVerification] = []
    supported_count = 0
    partial_count = 0
    unsupported_count = 0
    unfaithful_citation_count = 0

    for claim in verifiable_claims:
        claim_text = _CITATION_RE.sub("", claim).strip()
        cited = [int(m) for m in _CITATION_RE.findall(claim)]
        unique_cited = list(dict.fromkeys(cited))
        valid_cited = [i for i in unique_cited if 1 <= i <= len(retrieved_chunks)]
        invalid_cited = [i for i in unique_cited if not (1 <= i <= len(retrieved_chunks))]

        # Check support across every retrieved chunk to identify actual evidence sources.
        scored_chunks: list[tuple[float, list[str], ChunkRecord]] = []
        for chunk in retrieved_chunks:
            score, unmatched = _score_claim_against_text(claim_text, chunk.text)
            scored_chunks.append((score, unmatched, chunk))
        scored_chunks.sort(key=lambda item: item[0], reverse=True)

        # Also evaluate combined support from all retrieved chunks in case a claim synthesizes two chunks.
        combined_text = "\n".join(chunk.text for chunk in retrieved_chunks)
        combined_score, combined_unmatched = _score_claim_against_text(claim_text, combined_text)

        best_single_score, best_single_unmatched, _ = scored_chunks[0]
        if combined_score > best_single_score:
            support_score = combined_score
            unmatched_literals = combined_unmatched
        else:
            support_score = best_single_score
            unmatched_literals = best_single_unmatched

        supporting_chunks = [
            chunk for score, _, chunk in scored_chunks if score >= partial_threshold
        ]
        if not supporting_chunks and combined_score >= partial_threshold:
            # Attribute chunks that share at least two content tokens with the claim.
            claim_toks = _content_tokens(claim_text)
            supporting_chunks = [
                chunk
                for chunk in retrieved_chunks
                if len(claim_toks & _content_tokens(chunk.text)) >= 2
            ]

        if support_score >= supported_threshold and not unmatched_literals:
            status = "supported"
            supported_count += 1
        elif support_score >= partial_threshold:
            status = "partially_supported"
            partial_count += 1
        else:
            status = "unsupported"
            unsupported_count += 1

        citation_supported: bool | None = None
        if unique_cited:
            if invalid_cited:
                citation_supported = False
            else:
                cited_text = "\n".join(retrieved_chunks[i - 1].text for i in valid_cited)
                cited_score, cited_unmatched = _score_claim_against_text(claim_text, cited_text)
                citation_supported = cited_score >= partial_threshold and not (
                    cited_unmatched and support_score >= supported_threshold
                )
            if citation_supported is False:
                unfaithful_citation_count += 1

        if invalid_cited:
            issue_type = "invalid_citation"
        elif status == "unsupported":
            issue_type = "unsupported"
        elif unmatched_literals:
            issue_type = "unmatched_literal"
        elif citation_supported is False:
            issue_type = "weak_citation_overlap"
        else:
            issue_type = "none"

        claim_results.append(
            ClaimVerification(
                claim=claim,
                status=status,
                support_score=round(support_score, 4),
                cited_indices=unique_cited,
                valid_citations=valid_cited,
                invalid_citations=invalid_cited,
                supporting_chunk_ids=[c.chunk_id for c in supporting_chunks],
                supporting_sources=[
                    {
                        "chunk_id": c.chunk_id,
                        "document_id": c.document_id,
                        "source": c.source_filename,
                        "page_number": c.page_number,
                    }
                    for c in supporting_chunks
                ],
                citation_supported=citation_supported,
                unmatched_numbers_or_codes=unmatched_literals,
                issue_type=issue_type,
            )
        )

    total_claims = len(claim_results)
    support_ratio = round((supported_count + 0.5 * partial_count) / total_claims, 4)

    warnings: list[str] = []
    if not citation_validation.all_citations_valid:
        invalid_str = ", ".join(f"[{i}]" for i in citation_validation.invalid_citations)
        warnings.append(f"Citation validity issue: marker(s) {invalid_str} do not match any retrieved chunk.")
    if unsupported_count > 0:
        warnings.append(
            f"Evidence support warning: {unsupported_count} claim(s) lack sufficient lexical support in the retrieved evidence."
        )
    if unfaithful_citation_count > 0 and citation_validation.all_citations_valid:
        warnings.append(
            f"Evidence support note: {unfaithful_citation_count} claim(s) have valid citation markers, "
            "but low heuristic lexical overlap with the cited chunk(s)."
        )
    if support_ratio < min_support_ratio:
        warnings.append(
            f"Evidence support note: overall heuristic overlap ratio ({support_ratio:.2f}) is below threshold ({min_support_ratio:.2f})."
        )
    if has_refusal:
        warnings.append("The answer noted insufficient evidence for part of the question.")

    insufficient_evidence = bool(
        unsupported_count > 0
        or support_ratio < min_support_ratio
        or has_refusal
    )
    is_grounded = bool(
        not insufficient_evidence
        and citation_validation.all_citations_valid
        and unfaithful_citation_count == 0
    )
    warning = " ".join(warnings) if warnings else None

    return VerificationResult(
        is_grounded=is_grounded,
        insufficient_evidence=insufficient_evidence,
        warning=warning,
        supported_claim_count=supported_count,
        partially_supported_claim_count=partial_count,
        unsupported_claim_count=unsupported_count,
        total_claims=total_claims,
        support_ratio=support_ratio,
        claims=[c.to_dict() for c in claim_results],
        citation_validation=citation_validation.to_dict(),
    )

from __future__ import annotations

from collections import Counter
import re
from typing import Any

from models import ChunkRecord
from verification import verify_answer as run_answer_verification


NOT_SPECIFIED_MESSAGE = "Not specified in the retrieved evidence."
NOT_APPLICABLE_MESSAGE = "Not applicable to this document type."
NO_SIMILARITIES_MESSAGE = "No meaningful content similarities were identified in the retrieved evidence."

COMPARISON_ASPECTS: tuple[str, ...] = (
    "objectives",
    "methodologies",
    "findings",
    "limitations",
    "conclusions",
)

JD_ASPECTS: tuple[str, ...] = (
    "role_objectives",
    "responsibilities",
    "qualifications",
    "working_requirements",
)

ASPECT_LABELS: dict[str, str] = {
    "objectives": "Objectives",
    "methodologies": "Methodologies",
    "findings": "Findings",
    "limitations": "Limitations",
    "conclusions": "Conclusions",
    "role_objectives": "Role Objectives",
    "responsibilities": "Responsibilities",
    "qualifications": "Qualifications",
    "working_requirements": "Working Requirements",
}

_JD_ASPECT_QUERIES: dict[str, str] = {
    "role_objectives": "role objective internship goal support team opex targets mission purpose",
    "responsibilities": "responsibilities duties maintaining tracking coordinating vendor orders documentation",
    "qualifications": "qualifications degree btech bachelor skills experience engineering branch graduation",
    "working_requirements": "working requirements shifts environment distribution construction ladders stairs access travel",
}

_JD_STRONG_CUES: dict[str, set[str]] = {
    "role_objectives": {"role", "intern", "internship", "opex", "targets", "mission", "purpose", "objective"},
    "responsibilities": {"responsibilities", "responsibility", "duties", "maintaining", "coordinating", "tracking", "supporting", "purchasing", "reorder", "monitoring", "vendor"},
    "qualifications": {"qualifications", "qualification", "degree", "bachelor", "btech", "graduation", "enrolled", "pursuing", "experience", "skills", "proficient"},
    "working_requirements": {"shifts", "shift", "construction", "distribution", "warehouse", "ladders", "stairs", "gangways", "relocate", "travel", "physical", "onsite"},
}

_JD_WEAK_CUES: dict[str, set[str]] = {
    "role_objectives": {"team", "teams", "business", "operations", "program", "cost"},
    "responsibilities": {"facility", "facilities", "documentation", "portal", "requests", "follow", "following", "ensure", "ensuring"},
    "qualifications": {"basic", "preferred", "branches", "engineering", "knowledge", "class"},
    "working_requirements": {"environment", "access", "areas", "building", "safely", "ability", "able"},
}

_ASPECT_QUERIES: dict[str, str] = {
    "objectives": "objective objectives goal goals aim aims purpose motivation problem proposed",
    "methodologies": "methodology method approach architecture framework algorithm pipeline dataset experiment experiments procedure",
    "findings": "finding findings evaluation result results metric metrics accuracy precision recall performance outcome",
    "limitations": "limitation limitations drawback drawbacks shortcoming constraint constraints weakness sensitivity caveat challenge challenges",
    "conclusions": "conclusion conclusions conclude summary future work directions recommendation takeaway overall",
}

# Strong cues indicate direct section/conceptual discussion of an aspect.
_STRONG_ASPECT_CUES: dict[str, set[str]] = {
    "objectives": {
        "objective", "objectives", "goal", "goals", "aim", "aims",
        "purpose", "motivation", "propose", "proposed", "problem",
    },
    "methodologies": {
        "methodology", "approach", "architecture", "framework", "algorithm", "pipeline",
        "dataset", "datasets", "experiment", "experiments", "procedure",
        "implementation", "workflow", "technique", "techniques",
    },
    "findings": {
        "finding", "findings", "evaluation", "metric", "metrics",
        "accuracy", "precision", "recall", "f1", "mrr", "benchmark",
        "outperforms", "achieved", "demonstrates", "demonstrated", "significant",
    },
    "limitations": {
        "limitation", "limitations", "drawback", "drawbacks",
        "shortcoming", "shortcomings", "weakness", "weaknesses",
        "caveat", "caveats", "constraint", "constraints", "threat",
        "threats", "sensitivity", "bottleneck",
    },
    "conclusions": {
        "conclusion", "conclusions", "conclude", "concluded",
        "takeaway", "takeaways", "recommend", "recommendation",
        "recommendations", "future", "directions",
    },
}

# Weak cues support relevance only when paired with another cue or strong hybrid score.
_WEAK_ASPECT_CUES: dict[str, set[str]] = {
    "objectives": {"address", "addresses", "designed", "intended", "target", "targets", "scope"},
    "methodologies": {"method", "methods", "model", "training", "design", "system", "testing", "analysis", "retrieval"},
    "findings": {"result", "results", "outcome", "outcomes", "score", "performance", "improved", "observed", "shows", "showed", "latency", "indicates", "indicated", "reduction"},
    "limitations": {"challenge", "challenges", "gap", "gaps", "limited", "restricted", "cannot", "unable", "risk", "risks", "insufficient", "bias", "overhead", "sensitive"},
    "conclusions": {"summary", "summarize", "overall", "therefore", "thus", "finally", "promising", "closing"},
}

_BOILERPLATE_PHRASES = (
    "equal opportunity employer",
    "basic qualifications",
    "preferred qualifications",
    "without limitation",
    "authorized to work",
    "disability accommodation",
    "reasonable accommodation",
    "all qualified applicants",
)

_TECHNICAL_SHORT_TERMS = {
    "llm", "llms", "rag", "nlp", "bm25", "faiss", "api", "ocr",
    "mrr", "sql", "pdf", "pdfs", "gpu", "cpu", "cnn", "rnn", "ner", "kg",
}

_WORD_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*")
_NUMBER_ONLY_RE = re.compile(r"^\d+(?:\.\d+)?$")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "about", "that", "this", "these", "those", "it", "its", "or", "and",
    "but", "if", "then", "than", "so", "such", "also", "only", "very",
    "has", "have", "had", "do", "does", "did", "will", "would", "can",
    "could", "should", "may", "might", "must", "we", "you", "they", "their",
    "our", "using", "used", "use", "based", "paper", "document", "documents",
    "section", "page", "retrieved", "evidence", "text", "notes", "more", "most",
    "both", "each", "other", "between", "while", "during", "when", "where",
    "which", "what", "how", "why", "who", "however", "therefore", "thus",
    "table", "figure", "work", "works", "working", "often", "result", "results",
    "analysis", "support", "supports", "supporting", "supported", "system",
    "systems", "information", "data", "study", "studies", "model", "models",
    "approach", "method", "methods", "process", "task", "tasks", "time",
    "level", "number", "group", "users", "user", "participants", "participant",
    "research", "higher", "lower", "high", "low", "new", "good", "better",
    "best", "previous", "future", "following", "including", "across", "within",
    "different", "multiple", "various", "important", "ability", "well", "many",
    "need", "needs", "make", "set", "relevant", "ensure", "report", "reports",
    "related", "provide", "provides", "example", "available", "given", "show",
    "shows", "showed", "found", "like", "one", "two", "three", "first", "second",
    "third", "overall", "total", "per", "via", "etc", "all", "any", "some",
    "much", "just", "even", "still", "through", "because", "before", "after",
    "under", "over", "among", "them", "onto", "against", "without", "generated",
    "opportunity", "opportunities", "key", "large", "small", "several", "specific",
    "help", "helps", "allow", "allows", "used", "makes", "making", "takes",
}


_JD_PHRASES = (
    "equal opportunity employer",
    "basic qualifications",
    "preferred qualifications",
    "job description",
    "key responsibilities",
    "responsibilities include",
    "authorized to work",
    "reasonable accommodation",
    "work across shifts",
    "about the role",
    "compensation and benefits",
    "we are hiring",
    "apply now",
    "bachelor's degree",
    "b.tech/b.e",
)

_JD_WORD_RE = re.compile(
    r"\b(?:qualifications|responsibilities|internship|recruiter|hiring|salary|applicants|b\.tech)\b",
    re.IGNORECASE,
)

_PAPER_SIGNAL_RE = re.compile(
    r"\b(?:abstract|introduction|methodology|evaluation|experiment|experiments|dataset|datasets|"
    r"baseline|proposed|findings|limitations|conclusion|references|doi|et\s+al|figure|table)\b",
    re.IGNORECASE,
)

_JD_FILENAME_RE = re.compile(
    r"(?:^|[_\-\s])(?:jd|job[_\-\s]?description|job[_\-\s]?desc)(?:$|[_\-\s.])",
    re.IGNORECASE,
)
_PAPER_FILENAME_RE = re.compile(
    r"(?:^|[_\-\s])(?:paper|rag|conference|proceedings|journal|arxiv|ieee|acm|tvcg|survey|sensemaking|hypergraph)(?:$|[_\-\s.])",
    re.IGNORECASE,
)
_MANUAL_FILENAME_RE = re.compile(
    r"(?:^|[_\-\s])(?:manual|notes|log|logs|handbook|runbook|guide)(?:$|[_\-\s.])",
    re.IGNORECASE,
)
_PAPER_STRUCT_RE = re.compile(
    r"(?:\bdoi\s*:|\b10\.\d{4,}/|\barxiv:\s*\d{4}\.\d+|\bet\s+al\.?\b|\babstract\b|\breferences\b|\b[1-9]\)\s+[A-Z]{3,})",
    re.IGNORECASE,
)
_IEEE_FOOTER_RE = re.compile(r"\bVOLUME\s+\d+,\s+\d{4}\s+\d{3,}\b", re.IGNORECASE)
_IEEE_DOI_RE = re.compile(r"\bDigital\s+Object\s+Identifier\s+10\.\d{4,}/\S+", re.IGNORECASE)
_IEEE_RECEIVED_RE = re.compile(
    r"Received\s+\d+\s+[A-Za-z]+\s+\d{4},\s+accepted\s+.*?date\s+of\s+current\s+version\s+\d+\s+[A-Za-z]+\s+\d{4}\.?",
    re.IGNORECASE,
)
_INLINE_BIB_CITE_RE = re.compile(r"\s*\[\d+(?:\s*[,–-]\s*\d+)*\]")

_SIMILARITY_STOPWORDS = {
    "system", "systems", "information", "prompt", "prompts", "model", "models",
    "work", "works", "working", "analysis", "results", "result", "intelligent",
    "performance", "facilitate", "facilitates", "facilitating", "dataset", "datasets",
    "context", "contexts", "query", "queries", "response", "responses", "generation",
    "generated", "generate", "generating", "evaluate", "evaluation", "evaluated",
    "framework", "frameworks", "architecture", "technique", "techniques", "workflow",
    "algorithm", "algorithms", "experiment", "experiments", "experimental",
    "metric", "metrics", "baseline", "baselines", "proposed", "propose", "problem",
    "problems", "solution", "solutions", "feature", "features", "output", "outputs",
    "input", "inputs", "assistant", "assistants", "tool", "tools", "application",
    "applications", "effective", "efficient", "improve", "improved", "improving",
    "improvement", "improvements", "significant", "significantly", "potential",
    "enable", "enables", "enabled", "enabling", "reduce", "reduced", "reduces",
    "reducing", "enhance", "enhanced", "enhances", "enhancing", "scale", "real",
    "complex", "existing", "current", "modern", "recent", "traditional", "standard",
    "standards", "general", "primary", "major", "minor", "core", "main", "faster",
    "higher", "lower", "large", "small", "provide", "provides", "provided",
    "accuracy", "precision", "recall", "overview", "summary", "process", "processes",
    "design", "designed", "training", "approach", "approaches", "method", "methods",
    "task", "tasks", "group", "groups", "users", "user", "participants", "participant",
    "study", "studies", "research", "paper", "document", "documents", "section",
    "objective", "objectives", "goal", "goals", "aim", "aims", "purpose",
    "methodology", "findings", "finding", "limitation", "limitations",
    "conclusion", "conclusions", "conclude", "concluded", "directions",
    "abstract", "introduction", "references", "constraint", "constraints",
    "drawback", "drawbacks", "challenge", "challenges", "recommendation",
    "recommendations", "motivation", "takeaway", "takeaways",
    "publication", "extending", "pipeline", "domains", "domain", "different",
    "related", "important", "possible", "specific", "overall", "including",
    "using", "based", "support", "supports", "supporting", "supported",
    "construction", "content", "contents", "access", "engineering",
}

_CITATION_TOKEN_RE = re.compile(r"\[(\d+)\]")
_TRAILING_CITE_CLUSTER_RE = re.compile(r"(\s*(?:\[\d+\]\s*)+)([.!?]?)\s*$")
_ADJACENT_DUP_CITE_RE = re.compile(r"(\[\d+\])(?:\s*\1)+")


def sanitize_prompt_text(text: str) -> str:
    """Strip only identifiable bibliography markers and IEEE running headers/footers for LLM prompts.

    Preserves normal numbered content (e.g., '3) CONTEXT CONSTRUCTION', '0.876', '1200 Hz')
    and never mutates the original indexed ChunkRecord.text.
    """

    cleaned = _IEEE_RECEIVED_RE.sub(" ", text or "")
    cleaned = _IEEE_DOI_RE.sub(" ", cleaned)
    cleaned = _IEEE_FOOTER_RE.sub(" ", cleaned)
    cleaned = _INLINE_BIB_CITE_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def detect_document_type(doc_chunks: list[ChunkRecord], source_filename: str = "") -> str:
    """Classify a document as job_description, research_paper, or technical_document.

    Uses combined word-boundary filename and content signals. Never classifies a document
    as a job_description solely because the word 'intern' appears.
    """

    filename = source_filename or (doc_chunks[0].source_filename if doc_chunks else "")
    full_text = " ".join((chunk.text or "") for chunk in doc_chunks)
    lowered = " ".join(full_text.lower().split())

    has_jd_filename = bool(_JD_FILENAME_RE.search(filename))
    has_paper_filename = bool(_PAPER_FILENAME_RE.search(filename))
    has_manual_filename = bool(_MANUAL_FILENAME_RE.search(filename))

    jd_phrase_hits = sum(1 for phrase in _JD_PHRASES if phrase in lowered)
    jd_word_hits = len(set(m.group(0).lower() for m in _JD_WORD_RE.finditer(full_text)))
    paper_struct_hits = len(_PAPER_STRUCT_RE.findall(full_text))
    paper_hits = len(_PAPER_SIGNAL_RE.findall(full_text))

    # Require strong combined JD signals and absence of strong academic structure.
    if (jd_phrase_hits >= 2 or (has_jd_filename and (jd_phrase_hits >= 1 or jd_word_hits >= 2))) and paper_struct_hits < 3:
        return "job_description"
    if (paper_struct_hits >= 2 and paper_hits >= 4) or (paper_struct_hits >= 3 and jd_phrase_hits == 0) or (paper_hits >= 8 and jd_phrase_hits == 0):
        return "research_paper"
    if has_paper_filename and (paper_hits >= 3 or paper_struct_hits >= 2) and not has_manual_filename:
        return "research_paper"
    if has_manual_filename and paper_struct_hits < 2:
        return "technical_document"
    if paper_hits >= 4 and jd_phrase_hits == 0 and not has_manual_filename:
        return "research_paper"
    return "technical_document"


def deduplicate_citations(text: str) -> str:
    """Remove redundant duplicate citations without altering valid unique or invalid markers.

    - Collapses immediately adjacent identical markers (e.g., ``[1] [1]`` -> ``[1]``).
    - Removes citation markers in a pure trailing paragraph cluster ONLY when every such
      marker already appeared earlier in that same paragraph.
    - Never replaces an invalid citation marker with a valid one.
    """

    if not text:
        return text

    paragraphs = re.split(r"(\n\s*\n)", text)
    cleaned_parts: list[str] = []

    for part in paragraphs:
        if not part or re.fullmatch(r"\n\s*\n", part):
            cleaned_parts.append(part)
            continue

        # Collapse immediately adjacent duplicates like "[1] [1]" -> "[1]".
        para = _ADJACENT_DUP_CITE_RE.sub(r"\1", part)

        # Inspect a pure trailing citation cluster at the end of the paragraph.
        match = _TRAILING_CITE_CLUSTER_RE.search(para)
        if match:
            prefix = para[: match.start()]
            cluster_text = match.group(1)
            trailing_punct = match.group(2)
            earlier_cites = {int(m) for m in _CITATION_TOKEN_RE.findall(prefix)}
            cluster_cites = [int(m) for m in _CITATION_TOKEN_RE.findall(cluster_text)]

            # Only prune when there is actual prose/claims earlier in the paragraph.
            if earlier_cites and prefix.strip():
                kept: list[int] = []
                seen_kept: set[int] = set()
                for num in cluster_cites:
                    if num not in earlier_cites and num not in seen_kept:
                        kept.append(num)
                        seen_kept.add(num)
                if not kept:
                    para = prefix.rstrip()
                    if trailing_punct and (not para or para[-1] not in ".!?"):
                        para += trailing_punct
                elif len(kept) < len(cluster_cites):
                    rebuilt = " ".join(f"[{n}]" for n in kept)
                    para = f"{prefix.rstrip()} {rebuilt}{trailing_punct}"

        cleaned_parts.append(para)

    return "".join(cleaned_parts)


def _tokenize(text: str, *, for_similarity: bool = False) -> list[str]:
    tokens: list[str] = []
    for raw in _WORD_RE.findall(text):
        tok = raw.lower()
        if _NUMBER_ONLY_RE.match(tok):
            continue
        if tok in _STOPWORDS:
            continue
        if for_similarity and tok in _SIMILARITY_STOPWORDS:
            continue
        if len(tok) < 4 and tok not in _TECHNICAL_SHORT_TERMS:
            continue
        tokens.append(tok)
    return tokens


def _is_boilerplate_chunk(text: str, strong_cues_matched: set[str]) -> bool:
    lowered = " ".join((text or "").lower().split())
    if any(phrase in lowered for phrase in _BOILERPLATE_PHRASES):
        # Allow a chunk through only if it has multiple distinct strong research cues.
        return len(strong_cues_matched) < 2
    if lowered.count("http://") + lowered.count("https://") + lowered.count("doi.org") >= 2 and len(strong_cues_matched) == 0:
        return True
    return False


def _clean_overlap_prefix(text: str) -> str:
    compact = " ".join((text or "").split()).strip()
    # Strip a single orphaned non-word letter left at the start by character-based chunk overlap.
    compact = re.sub(r"^(?:[b-hj-z]|[\.,;:])\s+", "", compact)
    return compact


def _snippet(text: str, max_chars: int = 240, *, strip_source_citations: bool = True) -> str:
    compact = _clean_overlap_prefix(text)
    if strip_source_citations:
        # Remove bracketed bibliography markers originating inside the PDF text so they
        # are not mistaken for this system's [1]..[K] RAG chunk citations.
        compact = re.sub(r"\s*\[\d+(?:\s*[,–-]\s*\d+)*\]", "", compact)
        compact = re.sub(r"\s+", " ", compact).strip()
    if len(compact) <= max_chars:
        if compact and compact[-1] not in ".!?":
            compact += "."
        return compact
    truncated = compact[:max_chars].rsplit(" ", 1)[0].strip() or compact[:max_chars].strip()
    return truncated.rstrip(".,;:") + "..."


def _format_citation_entry(idx: int, chunk: ChunkRecord, score: float = 0.0) -> dict[str, Any]:
    return {
        "citation_number": idx,
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "source": chunk.source_filename,
        "page_number": chunk.page_number,
        "score": round(float(score), 4),
    }


def _document_scoped_scores(
    service: Any,
    doc_chunks: list[ChunkRecord],
    query: str,
) -> dict[str, dict[str, float]]:
    """Compute dense and BM25 scores strictly restricted to one document's chunks."""

    allowed_ids = {chunk.chunk_id for chunk in doc_chunks}
    pool_size = max(len(service.chunk_records), 1)
    dense_map: dict[str, float] = {cid: 0.0 for cid in allowed_ids}
    bm25_map: dict[str, float] = {cid: 0.0 for cid in allowed_ids}

    if query.strip() and allowed_ids:
        for chunk, score in service._dense_search(query, top_k=pool_size):
            if chunk.chunk_id in allowed_ids:
                dense_map[chunk.chunk_id] = float(score)
        if service.bm25_retriever is not None:
            for chunk, score in service.bm25_retriever.search(query, top_k=pool_size):
                if chunk.chunk_id in allowed_ids:
                    bm25_map[chunk.chunk_id] = float(score)

    max_bm25 = max(bm25_map.values(), default=0.0)
    combined: dict[str, dict[str, float]] = {}
    for cid in allowed_ids:
        d_raw = dense_map[cid]
        b_raw = bm25_map[cid]
        d_norm = max(0.0, d_raw)
        b_norm = (b_raw / max_bm25) if max_bm25 > 0 else 0.0
        combined[cid] = {
            "dense_score": d_raw,
            "bm25_score": b_raw,
            "hybrid_score": round(0.5 * d_norm + 0.5 * b_norm, 4),
        }
    return combined


def _aspect_schema_for_doc_type(doc_type: str) -> tuple[str, ...]:
    if doc_type == "job_description":
        return JD_ASPECTS
    return COMPARISON_ASPECTS


def _retrieve_aspect_map(
    service: Any,
    doc_chunks: list[ChunkRecord],
    *,
    aspects: tuple[str, ...],
    queries: dict[str, str],
    strong_map: dict[str, set[str]],
    weak_map: dict[str, set[str]],
    focus_query: str | None = None,
    max_per_aspect: int = 2,
    skip_boilerplate: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    raw_by_aspect: dict[str, list[dict[str, Any]]] = {}
    for aspect in aspects:
        strong_cues = strong_map[aspect]
        weak_cues = weak_map[aspect]
        all_cues = strong_cues | weak_cues
        aspect_query = queries[aspect]
        if focus_query and focus_query.strip():
            aspect_query = f"{focus_query.strip()} {aspect_query}"
        scores = _document_scoped_scores(service, doc_chunks, aspect_query)

        candidates: list[dict[str, Any]] = []
        for chunk in doc_chunks:
            chunk_tokens = set(_WORD_RE.findall(chunk.text.lower()))
            matched_strong = sorted(chunk_tokens & strong_cues)
            matched_weak = sorted(chunk_tokens & weak_cues)
            matched_cues = sorted(chunk_tokens & all_cues)
            if not matched_cues:
                continue
            if skip_boilerplate and _is_boilerplate_chunk(chunk.text, set(matched_strong)):
                continue

            sc = scores.get(chunk.chunk_id, {"dense_score": 0.0, "bm25_score": 0.0, "hybrid_score": 0.0})
            hybrid = sc["hybrid_score"]
            dense = sc["dense_score"]

            qualifies = (
                (len(matched_strong) >= 2)
                or (len(matched_strong) >= 1 and hybrid >= 0.20)
                or (len(matched_cues) >= 2 and hybrid >= 0.30)
                or (dense >= 0.50 and hybrid >= 0.45 and len(matched_cues) >= 1)
            )
            if not qualifies:
                continue

            cue_bonus = min(0.50, 0.20 * len(matched_strong) + 0.08 * len(matched_weak))
            aspect_rank_score = hybrid + cue_bonus
            candidates.append(
                {
                    "chunk": chunk,
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "source": chunk.source_filename,
                    "page_number": chunk.page_number,
                    "text": chunk.text,
                    "score": round(float(aspect_rank_score), 4),
                    "hybrid_score": round(float(hybrid), 4),
                    "dense_score": round(float(dense), 4),
                    "bm25_score": round(float(sc["bm25_score"]), 4),
                    "matched_cues": matched_cues,
                    "matched_strong_cues": matched_strong,
                }
            )

        candidates.sort(
            key=lambda item: (item["score"], len(item["matched_strong_cues"]), len(item["matched_cues"]), -item["chunk"].chunk_index),
            reverse=True,
        )
        raw_by_aspect[aspect] = candidates

    # Avoid reusing the same weak chunk across aspects; also prefer distinct chunks when alternatives exist.
    best_aspect_for_weak_chunk: dict[str, tuple[str, float]] = {}
    for aspect, candidates in raw_by_aspect.items():
        for item in candidates:
            if not item["matched_strong_cues"]:
                cid = item["chunk_id"]
                prev = best_aspect_for_weak_chunk.get(cid)
                if prev is None or item["score"] > prev[1]:
                    best_aspect_for_weak_chunk[cid] = (aspect, item["score"])

    used_chunk_ids: set[str] = set()
    aspect_evidence: dict[str, list[dict[str, Any]]] = {}
    for aspect in aspects:
        eligible = [
            item
            for item in raw_by_aspect[aspect]
            if item["matched_strong_cues"] or best_aspect_for_weak_chunk.get(item["chunk_id"], (None, 0.0))[0] == aspect
        ]
        fresh = [item for item in eligible if item["chunk_id"] not in used_chunk_ids]
        picked: list[dict[str, Any]] = []
        for pool in (fresh, eligible):
            for item in pool:
                if len(picked) >= max_per_aspect:
                    break
                if item["chunk_id"] not in {p["chunk_id"] for p in picked}:
                    picked.append(item)
            if len(picked) >= max_per_aspect:
                break
        for item in picked:
            used_chunk_ids.add(item["chunk_id"])
        aspect_evidence[aspect] = picked

    return aspect_evidence


def retrieve_document_aspect_evidence(
    service: Any,
    doc_chunks: list[ChunkRecord],
    *,
    focus_query: str | None = None,
    max_per_aspect: int = 2,
    doc_type: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Retrieve aspect-specific evidence strictly from one document's chunks based on document type."""

    resolved_doc_type = doc_type or detect_document_type(doc_chunks)
    if resolved_doc_type == "job_description":
        return _retrieve_aspect_map(
            service,
            doc_chunks,
            aspects=JD_ASPECTS,
            queries=_JD_ASPECT_QUERIES,
            strong_map=_JD_STRONG_CUES,
            weak_map=_JD_WEAK_CUES,
            focus_query=focus_query,
            max_per_aspect=max_per_aspect,
            skip_boilerplate=False,
        )
    return _retrieve_aspect_map(
        service,
        doc_chunks,
        aspects=COMPARISON_ASPECTS,
        queries=_ASPECT_QUERIES,
        strong_map=_STRONG_ASPECT_CUES,
        weak_map=_WEAK_ASPECT_CUES,
        focus_query=focus_query,
        max_per_aspect=max_per_aspect,
        skip_boilerplate=True,
    )


def _select_summary_chunks(
    doc_chunks: list[ChunkRecord],
    aspect_evidence: dict[str, list[dict[str, Any]]],
    max_chunks: int,
) -> list[tuple[ChunkRecord, float]]:
    ordered = sorted(doc_chunks, key=lambda c: (c.chunk_index, c.chunk_id))
    selected: dict[str, tuple[ChunkRecord, float]] = {}

    if ordered:
        selected[ordered[0].chunk_id] = (ordered[0], 1.0)
    for aspect in aspect_evidence:
        for item in aspect_evidence.get(aspect, [])[:1]:
            chunk = item["chunk"]
            if len(selected) >= max_chunks:
                break
            existing = selected.get(chunk.chunk_id)
            if existing is None or item["score"] > existing[1]:
                selected[chunk.chunk_id] = (chunk, float(item["score"]))
    if ordered and len(selected) < max_chunks:
        last = ordered[-1]
        selected.setdefault(last.chunk_id, (last, 0.5))

    if len(selected) < max_chunks and len(ordered) > len(selected):
        step = max(1, len(ordered) // max(max_chunks, 1))
        for chunk in ordered[::step]:
            if len(selected) >= max_chunks:
                break
            selected.setdefault(chunk.chunk_id, (chunk, 0.25))

    ranked = sorted(selected.values(), key=lambda pair: (pair[0].chunk_index, pair[0].chunk_id))
    return ranked[:max_chunks]


def _attach_citation(text: str, citation_text: str) -> str:
    stripped = (text or "").strip()
    if not citation_text:
        return stripped
    if stripped.endswith("..."):
        return f"{stripped[:-3].rstrip()} {citation_text}..."
    if stripped and stripped[-1] in ".!?":
        return f"{stripped[:-1]} {citation_text}{stripped[-1]}"
    return f"{stripped} {citation_text}".strip()


def _build_extractive_summary(selected: list[tuple[ChunkRecord, float]]) -> str:
    if not selected:
        return NOT_SPECIFIED_MESSAGE
    statements = [_attach_citation(_snippet(chunk.text, max_chars=240), f"[{idx}]") for idx, (chunk, _) in enumerate(selected, start=1)]
    return " ".join(statements)


def _build_summary_prompt(source_filename: str, selected: list[tuple[ChunkRecord, float]], doc_type: str = "research_paper") -> str:
    max_cite = len(selected)
    aspect_list = ", ".join(ASPECT_LABELS[a].lower() for a in _aspect_schema_for_doc_type(doc_type))
    context_lines = [
        f"[{idx}] source={chunk.source_filename}; chunk_id={chunk.chunk_id}; page={chunk.page_number}\n{sanitize_prompt_text(chunk.text)}"
        for idx, (chunk, _) in enumerate(selected, start=1)
    ]
    return (
        f"Summarize the {doc_type.replace('_', ' ')} '{source_filename}' using ONLY the numbered evidence excerpts below. "
        f"Cover {aspect_list} ONLY when explicitly present. "
        "If an aspect is absent, write 'Not specified in the retrieved evidence.' "
        f"Do not invent facts, metrics, or details. ONLY use citation markers from [1] to [{max_cite}]. "
        f"Never cite any number above [{max_cite}] or below [1]. "
        "Cite each claim once inline using [n]. "
        "Do not repeat citations at the end of a paragraph if already cited inline.\n\n"
        "Retrieved Evidence:\n" + "\n\n".join(context_lines)
    )


def summarize_document_record(
    service: Any,
    document_id: str,
    *,
    top_k: int = 6,
    focus_query: str | None = None,
) -> dict[str, Any] | None:
    """Summarize a single indexed document strictly from its own retrieved chunks."""

    doc_chunks = [chunk for chunk in service.chunk_records if chunk.document_id == document_id]
    if not doc_chunks:
        return None

    doc_chunks = sorted(doc_chunks, key=lambda c: (c.chunk_index, c.chunk_id))
    first_chunk = doc_chunks[0]
    doc_type = detect_document_type(doc_chunks, source_filename=first_chunk.source_filename)
    doc_aspects = _aspect_schema_for_doc_type(doc_type)
    registry_record = service.registry.documents.get(document_id)
    page_numbers = [c.page_number for c in doc_chunks if c.page_number is not None]
    page_count = registry_record.page_count if (registry_record and registry_record.page_count is not None) else (
        max(page_numbers) if page_numbers else None
    )

    aspect_evidence = retrieve_document_aspect_evidence(
        service, doc_chunks, focus_query=focus_query, max_per_aspect=2, doc_type=doc_type
    )
    selected = _select_summary_chunks(doc_chunks, aspect_evidence, max_chunks=max(1, top_k))
    chunk_records = [chunk for chunk, _ in selected]
    chunk_to_idx = {chunk.chunk_id: idx for idx, (chunk, _) in enumerate(selected, start=1)}

    citations = [_format_citation_entry(idx, chunk, score) for idx, (chunk, score) in enumerate(selected, start=1)]
    fallback_summary = _build_extractive_summary(selected)
    prompt = _build_summary_prompt(first_chunk.source_filename, selected, doc_type=doc_type)
    raw_summary_text, generation_mode = service.answer_generator.generate_from_prompt(prompt, fallback_summary)
    summary_text = deduplicate_citations(raw_summary_text)

    verification = run_answer_verification(
        summary_text,
        chunk_records,
        supported_threshold=service.config.verification_supported_threshold,
        partial_threshold=service.config.verification_partial_threshold,
        min_support_ratio=service.config.verification_min_support_ratio,
    ).to_dict()

    formatted_aspects: dict[str, dict[str, Any]] = {}
    for aspect in doc_aspects:
        items = aspect_evidence.get(aspect, [])
        if not items:
            formatted_aspects[aspect] = {
                "found": False,
                "status": "not_specified",
                "summary": NOT_SPECIFIED_MESSAGE,
                "evidence": [],
                "citations": [],
            }
            continue
        ev_list: list[dict[str, Any]] = []
        aspect_cites: list[int] = []
        parts: list[str] = []
        for item in items:
            chunk = item["chunk"]
            local_idx = chunk_to_idx.get(chunk.chunk_id)
            cite_tag = f"[{local_idx}]" if local_idx is not None else ""
            if local_idx is not None and local_idx not in aspect_cites:
                aspect_cites.append(local_idx)
            parts.append(_attach_citation(_snippet(chunk.text, max_chars=220), cite_tag))
            ev_list.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "source": chunk.source_filename,
                    "page_number": chunk.page_number,
                    "text": chunk.text,
                    "score": item["score"],
                    "dense_score": item["dense_score"],
                    "bm25_score": item["bm25_score"],
                    "matched_cues": item["matched_cues"],
                    "citation_number": local_idx,
                }
            )
        formatted_aspects[aspect] = {
            "found": True,
            "status": "found",
            "summary": " ".join(parts),
            "evidence": ev_list,
            "citations": aspect_cites,
        }

    return {
        "document_id": document_id,
        "source_filename": first_chunk.source_filename,
        "source_type": first_chunk.source_type,
        "document_type": doc_type,
        "citation_scope": "document_summary",
        "prompt_chunk_count": len(selected),
        "page_count": page_count,
        "chunk_count": len(doc_chunks),
        "is_uploaded": bool(first_chunk.metadata.get("is_uploaded")),
        "generation_mode": generation_mode,
        "summary": summary_text,
        "aspects": formatted_aspects,
        "citations": citations,
        "verification": verification,
        "citation_validation": verification["citation_validation"],
        "insufficient_evidence": verification["insufficient_evidence"],
        "warning": verification["warning"],
        "_aspect_raw": aspect_evidence,
        "_selected_chunks": selected,
    }


def _build_extractive_comparison(
    doc_summaries: list[dict[str, Any]],
    unified_chunks: list[ChunkRecord],
    chunk_to_unified_idx: dict[str, int],
) -> tuple[list[str], list[str], str]:
    """Build deterministic similarities, differences, and comparison summary from retrieved evidence."""

    doc_term_sets: dict[str, set[str]] = {}
    doc_term_counts: dict[str, Counter] = {}
    doc_best_chunk: dict[tuple[str, str], ChunkRecord] = {}

    for summary in doc_summaries:
        doc_id = summary["document_id"]
        counter: Counter = Counter()
        for chunk, _ in summary["_selected_chunks"]:
            toks = _tokenize(chunk.text, for_similarity=True)
            counter.update(toks)
            for tok in set(toks):
                doc_best_chunk.setdefault((doc_id, tok), chunk)
        doc_term_counts[doc_id] = counter
        doc_term_sets[doc_id] = set(counter.keys())

    term_doc_presence: Counter = Counter()
    for term_set in doc_term_sets.values():
        term_doc_presence.update(term_set)

    shared_terms = sorted(
        (term for term, count in term_doc_presence.items() if count >= 2),
        key=lambda t: (term_doc_presence[t], sum(doc_term_counts[d][t] for d in doc_term_counts), len(t), t),
        reverse=True,
    )

    similarities: list[str] = []
    if len(shared_terms) >= 2:
        top_shared = shared_terms[:6]
        cite_nums: list[int] = []
        for summary in doc_summaries:
            doc_id = summary["document_id"]
            for term in top_shared:
                chunk = doc_best_chunk.get((doc_id, term))
                if chunk and chunk.chunk_id in chunk_to_unified_idx:
                    num = chunk_to_unified_idx[chunk.chunk_id]
                    if num not in cite_nums:
                        cite_nums.append(num)
                    break
        cite_suffix = " " + " ".join(f"[{n}]" for n in cite_nums) if cite_nums else ""
        similarities.append(
            f"Shared domain concepts across the retrieved excerpts: {', '.join(top_shared)}{cite_suffix}."
        )
    else:
        similarities.append(NO_SIMILARITIES_MESSAGE)

    differences: list[str] = []
    for summary in doc_summaries:
        doc_id = summary["document_id"]
        other_terms: set[str] = set()
        for other_id, tset in doc_term_sets.items():
            if other_id != doc_id:
                other_terms.update(tset)
        unique_terms = sorted(
            (doc_term_sets[doc_id] - other_terms),
            key=lambda t: (doc_term_counts[doc_id][t], t),
            reverse=True,
        )[:5]
        if unique_terms:
            cite_num = None
            for term in unique_terms:
                chunk = doc_best_chunk.get((doc_id, term))
                if chunk and chunk.chunk_id in chunk_to_unified_idx:
                    cite_num = chunk_to_unified_idx[chunk.chunk_id]
                    break
            cite_suffix = f" [{cite_num}]" if cite_num is not None else ""
            differences.append(
                f"{summary['source_filename']} emphasizes distinct terms not found in the other selected excerpts: "
                f"{', '.join(unique_terms)}{cite_suffix}."
            )

        missing_aspects = [
            ASPECT_LABELS[a]
            for a in _aspect_schema_for_doc_type(summary["document_type"])
            if not summary["aspects"].get(a, {}).get("found")
        ]
        if missing_aspects:
            differences.append(
                f"{summary['source_filename']} had no explicit retrieved evidence for: {', '.join(missing_aspects)}."
            )

    if len({s["document_type"] for s in doc_summaries}) > 1:
        type_desc = ", ".join(f"{s['source_filename']} ({s['document_type'].replace('_', ' ')})" for s in doc_summaries)
        differences.append(f"Selected documents belong to different document types: {type_desc}.")

    if not differences:
        differences.append("No major lexical or aspect-coverage differences were detected in the retrieved excerpts.")

    summary_parts = similarities + differences
    return similarities, differences, " ".join(summary_parts)


def _build_comparison_prompt(
    doc_summaries: list[dict[str, Any]],
    unified_chunks: list[ChunkRecord],
    focus_query: str | None = None,
) -> str:
    max_cite = len(unified_chunks)
    doc_names = ", ".join(f"{s['source_filename']} ({s['document_type'].replace('_', ' ')})" for s in doc_summaries)
    focus_line = f"\nFocus question: {focus_query.strip()}\n" if focus_query and focus_query.strip() else "\n"
    evidence_blocks = [
        f"[{idx}] source={chunk.source_filename}; document_id={chunk.document_id}; chunk_id={chunk.chunk_id}; page={chunk.page_number}\n{sanitize_prompt_text(chunk.text)}"
        for idx, chunk in enumerate(unified_chunks, start=1)
    ]
    return (
        f"Compare the following documents: {doc_names}.{focus_line}"
        "Use ONLY the numbered evidence excerpts below. Clearly attribute every statement to its document. "
        "Respect each document's type: use objectives/methodologies/findings/limitations/conclusions for research papers "
        "and role objectives/responsibilities/qualifications/working requirements for job descriptions. "
        "If an aspect does not apply to a document type, write 'Not applicable to this document type.' "
        "If an applicable aspect is absent, write 'Not specified in the retrieved evidence.' "
        "Do NOT report generic words such as system, information, work, analysis, results, prompt, models, generated, "
        "support, or performance as similarities. If there are no meaningful shared domain concepts, write exactly: "
        f"'{NO_SIMILARITIES_MESSAGE}' Do not invent information. "
        f"ONLY use citation markers from [1] to [{max_cite}]. Never cite any number above [{max_cite}] or below [1]. "
        "Cite each claim once inline using [n]. Do not repeat citations at the end of a paragraph if already cited inline.\n\n"
        "Retrieved Evidence:\n" + "\n\n".join(evidence_blocks)
    )


def compare_document_records(
    service: Any,
    document_ids: list[str],
    *,
    focus_query: str | None = None,
    top_k_per_doc: int = 6,
) -> dict[str, Any]:
    """Compare two or more indexed documents strictly using per-document retrieved evidence."""

    unique_ids = list(dict.fromkeys(doc_id.strip() for doc_id in document_ids if doc_id and doc_id.strip()))
    if len(unique_ids) < 2:
        raise ValueError("Select at least two distinct documents to compare.")

    missing = [doc_id for doc_id in unique_ids if not any(c.document_id == doc_id for c in service.chunk_records)]
    if missing:
        raise LookupError(f"Document(s) not found: {', '.join(missing)}")

    doc_summaries: list[dict[str, Any]] = []
    for doc_id in unique_ids:
        summary = summarize_document_record(service, doc_id, top_k=top_k_per_doc, focus_query=focus_query)
        if summary is None:
            raise LookupError(f"Document not found: {doc_id}")
        doc_summaries.append(summary)

    # Build unified evidence pool preserving exact source/chunk/page attribution.
    unified_chunks: list[ChunkRecord] = []
    chunk_to_unified_idx: dict[str, int] = {}
    unified_citations: list[dict[str, Any]] = []

    for summary in doc_summaries:
        for chunk, score in summary["_selected_chunks"]:
            if chunk.chunk_id in chunk_to_unified_idx:
                continue
            idx = len(unified_chunks) + 1
            unified_chunks.append(chunk)
            chunk_to_unified_idx[chunk.chunk_id] = idx
            unified_citations.append(_format_citation_entry(idx, chunk, score))
        for aspect, items in summary["_aspect_raw"].items():
            for item in items:
                chunk = item["chunk"]
                if chunk.chunk_id in chunk_to_unified_idx:
                    continue
                idx = len(unified_chunks) + 1
                unified_chunks.append(chunk)
                chunk_to_unified_idx[chunk.chunk_id] = idx
                unified_citations.append(_format_citation_entry(idx, chunk, item["score"]))

    # Determine matrix rows based on the types of selected documents.
    doc_types_present = {s["document_type"] for s in doc_summaries}
    has_non_jd = any(dt != "job_description" for dt in doc_types_present)
    has_jd = "job_description" in doc_types_present
    matrix_aspects: list[str] = []
    if has_non_jd:
        matrix_aspects.extend(COMPARISON_ASPECTS)
    if has_jd:
        matrix_aspects.extend(JD_ASPECTS)

    # Build structured aspect comparison matrix with unified [n] citations.
    comparison_matrix: list[dict[str, Any]] = []
    for aspect in matrix_aspects:
        entries: dict[str, dict[str, Any]] = {}
        for summary in doc_summaries:
            doc_id = summary["document_id"]
            doc_type = summary["document_type"]
            applicable_aspects = _aspect_schema_for_doc_type(doc_type)
            if aspect not in applicable_aspects:
                entries[doc_id] = {
                    "document_id": doc_id,
                    "source_filename": summary["source_filename"],
                    "found": False,
                    "status": "not_applicable",
                    "summary": f"{NOT_APPLICABLE_MESSAGE} ({doc_type.replace('_', ' ')})",
                    "citations": [],
                    "evidence": [],
                }
                continue

            raw_items = summary["_aspect_raw"].get(aspect, [])
            if not raw_items:
                entries[doc_id] = {
                    "document_id": doc_id,
                    "source_filename": summary["source_filename"],
                    "found": False,
                    "status": "not_specified",
                    "summary": NOT_SPECIFIED_MESSAGE,
                    "citations": [],
                    "evidence": [],
                }
                continue
            parts: list[str] = []
            cite_nums: list[int] = []
            ev_entries: list[dict[str, Any]] = []
            for item in raw_items:
                chunk = item["chunk"]
                uidx = chunk_to_unified_idx[chunk.chunk_id]
                if uidx not in cite_nums:
                    cite_nums.append(uidx)
                parts.append(_attach_citation(_snippet(chunk.text, max_chars=220), f"[{uidx}]"))
                ev_entries.append(
                    {
                        "citation_number": uidx,
                        "chunk_id": chunk.chunk_id,
                        "document_id": chunk.document_id,
                        "source": chunk.source_filename,
                        "page_number": chunk.page_number,
                        "score": item["score"],
                        "matched_cues": item["matched_cues"],
                    }
                )
            entries[doc_id] = {
                "document_id": doc_id,
                "source_filename": summary["source_filename"],
                "found": True,
                "status": "found",
                "summary": " ".join(parts),
                "citations": cite_nums,
                "evidence": ev_entries,
            }
        comparison_matrix.append(
            {
                "aspect": aspect,
                "label": ASPECT_LABELS[aspect],
                "entries": entries,
            }
        )

    similarities, differences, fallback_text = _build_extractive_comparison(
        doc_summaries, unified_chunks, chunk_to_unified_idx
    )
    prompt = _build_comparison_prompt(doc_summaries, unified_chunks, focus_query=focus_query)
    raw_comparison_summary, generation_mode = service.answer_generator.generate_from_prompt(prompt, fallback_text)
    comparison_summary = deduplicate_citations(raw_comparison_summary)

    verification = run_answer_verification(
        comparison_summary,
        unified_chunks,
        supported_threshold=service.config.verification_supported_threshold,
        partial_threshold=service.config.verification_partial_threshold,
        min_support_ratio=service.config.verification_min_support_ratio,
    ).to_dict()

    # Strip internal scratch fields before returning JSON-serializable payloads.
    public_summaries: list[dict[str, Any]] = []
    for summary in doc_summaries:
        clean = {key: val for key, val in summary.items() if not key.startswith("_")}
        public_summaries.append(clean)

    return {
        "document_ids": unique_ids,
        "documents": public_summaries,
        "focus_query": focus_query,
        "generation_mode": generation_mode,
        "citation_scope": "comparison_unified",
        "prompt_chunk_count": len(unified_chunks),
        "comparison_summary": comparison_summary,
        "similarities": similarities,
        "differences": differences,
        "comparison_matrix": comparison_matrix,
        "citations": unified_citations,
        "verification": verification,
        "citation_validation": verification["citation_validation"],
        "insufficient_evidence": verification["insufficient_evidence"],
        "warning": verification["warning"],
    }


def strip_internal_summary_fields(summary: dict[str, Any]) -> dict[str, Any]:
    return {key: val for key, val in summary.items() if not key.startswith("_")}

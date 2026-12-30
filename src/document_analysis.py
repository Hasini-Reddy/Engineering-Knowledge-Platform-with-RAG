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
    "objectives": "objective objectives goal goals aim aims purpose motivation problem propose proposes proposed",
    "methodologies": "methodology method approach architecture framework algorithm pipeline dataset experiment experiments procedure",
    "findings": "finding findings evaluation result results metric metrics accuracy precision recall performance outcome",
    "limitations": "limitation limitations drawback drawbacks shortcoming constraint constraints weakness sensitivity caveat challenge challenges",
    "conclusions": "conclusion conclusions conclude summary future work directions recommendation takeaway overall",
}

# Strong cues indicate direct section/conceptual discussion of an aspect.
_STRONG_ASPECT_CUES: dict[str, set[str]] = {
    "objectives": {
        "objective", "objectives", "goal", "goals", "aim", "aims",
        "purpose", "motivation", "propose", "proposes", "proposed", "problem",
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

_PRIORITY_MULTIWORD_CONCEPTS: tuple[tuple[str, str], ...] = (
    ("semantic search", "semantic search"),
    ("document processing", "document processing"),
    ("entity linking", "entity linking"),
    ("knowledge graph", "knowledge graph"),
    ("hybrid retrieval", "hybrid retrieval"),
    ("vector search", "vector search"),
    ("retrieval-augmented generation", "RAG"),
    ("large language model", "LLMs"),
    ("large language models", "LLMs"),
)

_PRIORITY_DOMAIN_TERMS: set[str] = {
    "rag", "llm", "llms", "retrieval", "semantic", "search",
    "embeddings", "embedding", "bm25", "faiss", "vector", "vectors",
    "summarization", "nlp", "hypergraph", "sensemaking", "visualization",
    "clustering", "customs", "clearance", "tariff", "citation", "citations",
    "grounding", "hallucination", "ocr", "turbulence", "actuator", "oscillation",
}

_BROAD_SIMILARITY_TERMS: set[str] = {
    "legal", "law", "healthcare", "finance", "business", "global", "world",
    "market", "industry", "social", "human", "public", "private", "policy",
    "service", "services", "team", "teams", "project", "projects",
    "management", "operation", "operations", "potential", "ability",
    "amazon", "tomorrow", "international", "national", "university",
}

_METADATA_HEADER_RE = re.compile(
    r"(?:received\s+\d+\s+[a-z]+\s+\d{4}.*accepted|digital\s+object\s+identifier\s+10\.|date\s+of\s+publication)",
    re.IGNORECASE,
)
_PAPER_LEVEL_OBJECTIVE_RE = re.compile(
    r"(?:\babstract\b|\bthis\s+paper\b|\bthis\s+study\b|\bwe\s+propose\b|\bour\s+objective\b|\baims\s+to\b|\bin\s+this\s+work\b)",
    re.IGNORECASE,
)
_SUBCOMPONENT_OBJECTIVE_RE = re.compile(
    r"\bobjective\s+of\s+(?:the\s+)?(?:prompt|module|step|layer|component|stage|encoder|decoder)\b",
    re.IGNORECASE,
)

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
    "ieee", "acm", "springer", "elsevier", "reported", "report", "reports",
    "journal", "conference", "proceedings", "author", "authors", "preprint",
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


_AUTHOR_BIO_RE = re.compile(
    r"(?:\bwas\s+born\s+in\b|\breceived\s+the\s+(?:bachelor|master|b\.s|m\.s|ph\.d|b\.tech|m\.tech)|"
    r"\bcurrently\s+pursuing\s+the\s+(?:master|ph\.d|bachelor)|"
    r"\bresearch\s+interests?\s+includes?\b|\bawarded\s+the\s+(?:silver|gold|bronze)\s+prize\b)",
    re.IGNORECASE,
)
_REF_LIST_ENTRY_RE = re.compile(r"(?:\bvol\.\s*\d+|\bpp\.\s*\d+|\barxiv:\s*\d{4}\.\d+|\bisbn\b)", re.IGNORECASE)
_CONCLUSION_HEADING_RE = re.compile(
    r"(?:\b(?:iv|v|vi|vii|viii|\d+)\.\s*conclusions?\b|\bin\s+conclusion\b|\bfuture\s+(?:research|work)\s+will\b)",
    re.IGNORECASE,
)
_LIMITATION_DISCUSSION_RE = re.compile(
    r"(?:\bthis\s+limitation\b|\bmain\s+limitation|\bkey\s+limitation|\blimitations?\s+(?:of\s+our|include|first)|"
    r"\brequires?\s+further\s+optimization\b|\bheavily\s+depends\s+on\b|\bleave\s+(?:it\s+)?for\s+future\s+work|\blimitations?\.\s*first\b)",
    re.IGNORECASE,
)
_LIMITATION_STRENGTH_RE = re.compile(
    r"\b(?:address(?:ing|es)?|overcom(?:ing|es)?|mitigat(?:ing|es)?|resolv(?:ing|es)?)\s+(?:the\s+)?limitations?\b",
    re.IGNORECASE,
)


def _snippet(text: str, max_chars: int = 240, *, strip_source_citations: bool = True) -> str:
    # Rejoin PDF hyphenated line breaks before collapsing whitespace (does not mutate stored chunk.text).
    rejoined = re.sub(r"([a-zA-Z])-\s*\n+\s*([a-zA-Z])", r"\1\2", text or "")
    compact = _clean_overlap_prefix(rejoined)
    if strip_source_citations:
        # Remove bracketed bibliography markers originating inside the PDF text so they
        # are not mistaken for this system's [1]..[K] RAG chunk citations.
        compact = re.sub(r"\s*\[\d+(?:\s*[,–-]\s*\d+)*\]", "", compact)
        compact = re.sub(r"\s+", " ", compact).strip()
    # If overlap slicing left a leading lowercase mid-word fragment, advance to the first complete sentence.
    if compact and compact[0].islower():
        sent_start = re.search(r"[.!?]\s+([A-Z])", compact)
        if sent_start and len(compact) - sent_start.start(1) >= 35:
            compact = compact[sent_start.start(1) :].strip()
    if len(compact) <= max_chars:
        if compact and compact[-1] not in ".!?":
            compact += "."
        return compact
    window = compact[:max_chars]
    # Prefer ending at a complete sentence boundary when it keeps a substantive excerpt.
    last_sent = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
    if last_sent >= int(max_chars * 0.45):
        return window[: last_sent + 1].strip()
    truncated = window.rsplit(" ", 1)[0].strip() or window.strip()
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


def _is_metadata_header_chunk(text: str) -> bool:
    lowered = " ".join((text or "").lower().split())
    if _METADATA_HEADER_RE.search(lowered) and "abstract" not in lowered:
        return True
    # Affiliation-only fragments with no substantive sentence structure.
    if ("department of " in lowered or "university," in lowered) and len(_WORD_RE.findall(lowered)) < 45 and "abstract" not in lowered:
        return True
    # IEEE/journal author biography sections (never research conclusions or limitations).
    if len(_AUTHOR_BIO_RE.findall(lowered)) >= 1:
        return True
    # Reference-list chunks containing citation metadata rather than prose findings/conclusions.
    if len(_REF_LIST_ENTRY_RE.findall(lowered)) >= 2 and len(_CITATION_TOKEN_RE.findall(text or "")) >= 2:
        return True
    # Funding/acknowledgement-only chunks (skip only when lacking conclusion/limitation/finding statements).
    if re.search(r"^\s*(?:acknowledg?ements?|funding)\b", lowered) and not re.search(
        r"\b(?:conclude|conclusion|limitation|results|findings|proposed)\b", lowered
    ):
        return True
    return False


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
    doc_type: str = "technical_document",
) -> dict[str, list[dict[str, Any]]]:
    total_chunks = max(len(doc_chunks), 1)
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
        for pos, chunk in enumerate(doc_chunks):
            if skip_boilerplate and _is_metadata_header_chunk(chunk.text):
                continue
            chunk_tokens = set(_WORD_RE.findall(chunk.text.lower()))
            matched_strong = sorted(chunk_tokens & strong_cues)
            matched_weak = sorted(chunk_tokens & weak_cues)
            matched_cues = sorted(chunk_tokens & all_cues)
            explicit_section_match = (
                (aspect == "limitations" and doc_type == "research_paper" and bool(_LIMITATION_DISCUSSION_RE.search(chunk.text)))
                or (aspect == "conclusions" and doc_type == "research_paper" and bool(_CONCLUSION_HEADING_RE.search(chunk.text)))
            )
            if not matched_cues and not explicit_section_match:
                continue
            if skip_boilerplate and _is_boilerplate_chunk(chunk.text, set(matched_strong)):
                continue

            sc = scores.get(chunk.chunk_id, {"dense_score": 0.0, "bm25_score": 0.0, "hybrid_score": 0.0})
            hybrid = sc["hybrid_score"]
            dense = sc["dense_score"]

            qualifies = (
                explicit_section_match
                or (len(matched_strong) >= 2)
                or (len(matched_strong) >= 1 and hybrid >= 0.20)
                or (len(matched_cues) >= 2 and hybrid >= 0.30)
                or (dense >= 0.50 and hybrid >= 0.45 and len(matched_cues) >= 1)
            )
            if not qualifies:
                continue

            cue_bonus = min(0.50, 0.20 * len(matched_strong) + 0.08 * len(matched_weak))
            aspect_rank_score = hybrid + cue_bonus

            # Prefer document-level objectives (ABSTRACT / early paper statements) over sub-component objectives.
            if aspect == "objectives" and doc_type == "research_paper":
                if re.search(r"\babstract\b", chunk.text, re.IGNORECASE):
                    aspect_rank_score += 0.55
                if _PAPER_LEVEL_OBJECTIVE_RE.search(chunk.text):
                    aspect_rank_score += 0.30
                if pos / total_chunks <= 0.25:
                    aspect_rank_score += 0.20
                if _SUBCOMPONENT_OBJECTIVE_RE.search(chunk.text):
                    aspect_rank_score -= 0.45

            # Prioritize explicit limitation/conclusion headings and discussion over introductory or strength mentions.
            if aspect == "limitations" and doc_type == "research_paper":
                if _LIMITATION_DISCUSSION_RE.search(chunk.text):
                    aspect_rank_score += 0.65
                if _LIMITATION_STRENGTH_RE.search(chunk.text):
                    aspect_rank_score -= 0.40
                if _CONCLUSION_HEADING_RE.search(chunk.text):
                    aspect_rank_score -= 0.30
                if pos / total_chunks >= 0.55:
                    aspect_rank_score += 0.15
                if pos / total_chunks <= 0.25 and not _LIMITATION_DISCUSSION_RE.search(chunk.text):
                    aspect_rank_score -= 0.30

            if aspect == "conclusions" and doc_type == "research_paper":
                if _CONCLUSION_HEADING_RE.search(chunk.text):
                    aspect_rank_score += 0.60
                elif re.search(r"\b(?:future\s+work|future\s+directions|conclusions?)\b", chunk.text, re.IGNORECASE):
                    aspect_rank_score += 0.25
                if pos / total_chunks >= 0.65:
                    aspect_rank_score += 0.12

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

    # Avoid reusing the same weak chunk across aspects; also select #1 per aspect before #2
    # so one aspect's secondary slot never steals another aspect's primary evidence chunk.
    best_aspect_for_weak_chunk: dict[str, tuple[str, float]] = {}
    for aspect, candidates in raw_by_aspect.items():
        for item in candidates:
            if not item["matched_strong_cues"]:
                cid = item["chunk_id"]
                prev = best_aspect_for_weak_chunk.get(cid)
                if prev is None or item["score"] > prev[1]:
                    best_aspect_for_weak_chunk[cid] = (aspect, item["score"])

    eligible_by_aspect: dict[str, list[dict[str, Any]]] = {
        aspect: [
            item
            for item in raw_by_aspect[aspect]
            if item["matched_strong_cues"] or best_aspect_for_weak_chunk.get(item["chunk_id"], (None, 0.0))[0] == aspect
        ]
        for aspect in aspects
    }

    used_chunk_ids: set[str] = set()
    aspect_evidence: dict[str, list[dict[str, Any]]] = {aspect: [] for aspect in aspects}
    for slot in range(max_per_aspect):
        aspect_order = sorted(
            aspects,
            key=lambda a: (eligible_by_aspect[a][0]["score"] if eligible_by_aspect[a] else -1.0),
            reverse=True,
        )
        for aspect in aspect_order:
            eligible = eligible_by_aspect[aspect]
            if len(aspect_evidence[aspect]) >= max_per_aspect or not eligible:
                continue
            already_here = {p["chunk_id"] for p in aspect_evidence[aspect]}
            choice = next(
                (item for item in eligible if item["chunk_id"] not in used_chunk_ids and item["chunk_id"] not in already_here),
                None,
            )
            if choice is None and slot == 0:
                # Never leave an aspect empty on slot 0 if a qualifying chunk exists with strong cues.
                choice = next((item for item in eligible if item["chunk_id"] not in already_here), None)
            if choice is not None:
                aspect_evidence[aspect].append(choice)
                used_chunk_ids.add(choice["chunk_id"])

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
            doc_type=resolved_doc_type,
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
        doc_type=resolved_doc_type,
    )


def _select_summary_chunks(
    doc_chunks: list[ChunkRecord],
    aspect_evidence: dict[str, list[dict[str, Any]]],
    max_chunks: int,
) -> list[tuple[ChunkRecord, float]]:
    ordered = sorted(doc_chunks, key=lambda c: (c.chunk_index, c.chunk_id))
    selected: dict[str, tuple[ChunkRecord, float]] = {}

    if ordered:
        # Prefer the ABSTRACT or first substantive non-header chunk over IEEE publication metadata.
        first_substantive = next(
            (c for c in ordered[:8] if re.search(r"\babstract\b", c.text, re.IGNORECASE)),
            next((c for c in ordered[:8] if not _is_metadata_header_chunk(c.text)), ordered[0]),
        )
        selected[first_substantive.chunk_id] = (first_substantive, 1.0)
    for aspect in aspect_evidence:
        for item in aspect_evidence.get(aspect, [])[:1]:
            chunk = item["chunk"]
            if len(selected) >= max_chunks:
                break
            existing = selected.get(chunk.chunk_id)
            if existing is None or item["score"] > existing[1]:
                selected[chunk.chunk_id] = (chunk, float(item["score"]))
    if ordered and len(selected) < max_chunks:
        # Walk backwards to pick the last substantive content chunk, skipping author bios/references.
        last_substantive = next(
            (c for c in reversed(ordered) if not _is_metadata_header_chunk(c.text)),
            None,
        )
        if last_substantive is not None:
            selected.setdefault(last_substantive.chunk_id, (last_substantive, 0.5))

    if len(selected) < max_chunks and len(ordered) > len(selected):
        step = max(1, len(ordered) // max(max_chunks, 1))
        for chunk in ordered[::step]:
            if len(selected) >= max_chunks:
                break
            if _is_metadata_header_chunk(chunk.text):
                continue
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


def _summary_snippet(text: str, max_chars: int = 240) -> str:
    """Return a clean extractive snippet ending with a period and avoiding leading mid-word fragments."""

    cleaned = _snippet(text, max_chars=max_chars)
    # If the chunk started mid-word (e.g. 'al semantic pipeline...'), advance to the next capitalized sentence if available.
    if cleaned and cleaned[0].islower():
        sent_match = re.search(r"[.!?]\s+([A-Z][^.!?]{20,})", cleaned)
        if sent_match:
            cleaned = sent_match.group(1).strip()
    if cleaned.endswith("..."):
        cleaned = cleaned[:-3].rstrip(" ,;:-") + "."
    return cleaned


def _build_extractive_summary(selected: list[tuple[ChunkRecord, float]]) -> str:
    if not selected:
        return NOT_SPECIFIED_MESSAGE
    statements = [_attach_citation(_summary_snippet(chunk.text, max_chars=240), f"[{idx}]") for idx, (chunk, _) in enumerate(selected, start=1)]
    return " ".join(statements)


def _build_summary_prompt(
    source_filename: str,
    selected: list[tuple[ChunkRecord, float]],
    doc_type: str = "research_paper",
    missing_aspects: list[str] | None = None,
) -> str:
    max_cite = len(selected)
    aspect_list = ", ".join(ASPECT_LABELS[a].lower() for a in _aspect_schema_for_doc_type(doc_type))
    context_lines = [
        f"[{idx}] source={chunk.source_filename}; chunk_id={chunk.chunk_id}; page={chunk.page_number}\n{sanitize_prompt_text(chunk.text)}"
        for idx, (chunk, _) in enumerate(selected, start=1)
    ]
    if missing_aspects:
        missing_line = (
            f"The following categories lack retrieved evidence: {', '.join(missing_aspects)}. "
            "For those only, write 'Not specified in the retrieved evidence.' "
        )
    else:
        missing_line = (
            "All expected categories have retrieved evidence below; do NOT add "
            "'Not specified in the retrieved evidence.' boilerplate. "
        )
    return (
        f"Summarize the {doc_type.replace('_', ' ')} '{source_filename}' using ONLY the numbered evidence excerpts below. "
        f"Cover {aspect_list} strictly based on the excerpts. "
        f"{missing_line}"
        "Present claims strictly as supported by the excerpts; do not extrapolate or state unverified assumptions as facts. "
        f"ONLY use citation markers from [1] to [{max_cite}]. "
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

    missing_summary_aspects = [ASPECT_LABELS[a] for a in doc_aspects if not aspect_evidence.get(a)]
    citations = [_format_citation_entry(idx, chunk, score) for idx, (chunk, score) in enumerate(selected, start=1)]
    fallback_summary = _build_extractive_summary(selected)
    prompt = _build_summary_prompt(
        first_chunk.source_filename,
        selected,
        doc_type=doc_type,
        missing_aspects=missing_summary_aspects,
    )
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
        "_all_chunks": doc_chunks,
    }


def _analyze_shared_domain_concepts(
    doc_summaries: list[dict[str, Any]],
) -> tuple[list[str], list[str], dict[str, dict[str, ChunkRecord]], set[str]]:
    """Identify meaningful shared domain concepts supported across full document chunk sets.

    Returns ``(top_displayed_concepts, all_shared_concepts, concept_to_doc_chunk, all_shared_tokens)``
    where ``all_shared_concepts`` includes EVERY qualifying priority domain concept supported in at
    least two documents (no top-6 cap) and ``all_shared_tokens`` covers every shared token across
    at least two documents so similarities and differences stay strictly consistent and disjoint.
    """

    doc_chunks_map: dict[str, list[ChunkRecord]] = {
        s["document_id"]: s.get("_all_chunks") or [ch for ch, _ in s["_selected_chunks"]]
        for s in doc_summaries
    }
    doc_ids = list(doc_chunks_map.keys())

    concept_doc_counts: dict[str, dict[str, int]] = {}
    concept_doc_chunks: dict[str, dict[str, ChunkRecord]] = {}
    token_doc_presence: dict[str, set[str]] = {}

    def _record(label: str, doc_id: str, chunk: ChunkRecord) -> None:
        counts = concept_doc_counts.setdefault(label, {})
        counts[doc_id] = counts.get(doc_id, 0) + 1
        concept_doc_chunks.setdefault(label, {}).setdefault(doc_id, chunk)

    def _canonical_domain_label(tok: str) -> str:
        if tok in {"llm", "llms"}:
            return "LLMs"
        if tok == "rag":
            return "RAG"
        if tok == "bm25":
            return "BM25"
        if tok == "faiss":
            return "FAISS"
        if tok == "nlp":
            return "NLP"
        if tok == "ocr":
            return "OCR"
        if tok == "embedding":
            return "embeddings"
        return tok

    for doc_id in doc_ids:
        for chunk in doc_chunks_map[doc_id]:
            lowered = " ".join((chunk.text or "").lower().split())
            if _is_metadata_header_chunk(chunk.text):
                continue
            for phrase, label in _PRIORITY_MULTIWORD_CONCEPTS:
                if phrase in lowered:
                    _record(label, doc_id, chunk)
            for tok in set(_tokenize(chunk.text, for_similarity=True)):
                token_doc_presence.setdefault(tok, set()).add(doc_id)
                expanded = [tok]
                if "-" in tok or "_" in tok:
                    for sub in re.split(r"[-_]+", tok):
                        if (
                            sub
                            and not _NUMBER_ONLY_RE.match(sub)
                            and sub not in _STOPWORDS
                            and sub not in _SIMILARITY_STOPWORDS
                            and (len(sub) >= 4 or sub in _TECHNICAL_SHORT_TERMS)
                        ):
                            token_doc_presence.setdefault(sub, set()).add(doc_id)
                            expanded.append(sub)
                for candidate_tok in expanded:
                    if candidate_tok in _BROAD_SIMILARITY_TERMS:
                        continue
                    if candidate_tok in _PRIORITY_DOMAIN_TERMS:
                        _record(_canonical_domain_label(candidate_tok), doc_id, chunk)

    # Full shared token set computed BEFORE any top-six display cap.
    all_shared_tokens: set[str] = {tok for tok, docs in token_doc_presence.items() if len(docs) >= 2}
    for label, counts in concept_doc_counts.items():
        if len(counts) >= 2:
            low = label.lower()
            all_shared_tokens.add(low)
            all_shared_tokens.update(low.split())
            if low == "llms":
                all_shared_tokens.update({"llm", "llms"})
            elif low == "embeddings":
                all_shared_tokens.update({"embedding", "embeddings"})

    # Keep only concepts supported in >= 2 documents; prioritize technical domain terms & coverage.
    qualifying: list[tuple[str, float]] = []
    for label, counts in concept_doc_counts.items():
        if len(counts) < 2:
            continue
        is_multi = " " in label
        total_hits = sum(counts.values())
        score = (10.0 if is_multi else 0.0) + len(counts) * 5.0 + min(total_hits, 20) * 0.25
        qualifying.append((label, score))

    qualifying.sort(key=lambda pair: (pair[1], pair[0]), reverse=True)
    # Require >= 2 meaningful shared domain concepts before claiming similarity.
    if len(qualifying) < 2:
        return [], [], {}, all_shared_tokens
    # Deduplicate single words already covered by a selected multi-word concept (e.g., skip 'semantic'/'search' if 'semantic search' is kept).
    all_shared_labels: list[str] = []
    covered_words: set[str] = set()
    for label, _ in qualifying:
        lower_label = label.lower()
        if " " not in lower_label and lower_label in covered_words:
            continue
        all_shared_labels.append(label)
        if " " in lower_label:
            covered_words.update(lower_label.split())
    if len(all_shared_labels) < 2:
        return [], [], {}, all_shared_tokens
    top_labels = all_shared_labels[:6]
    return (
        top_labels,
        all_shared_labels,
        {label: concept_doc_chunks[label] for label in all_shared_labels},
        all_shared_tokens,
    )


def _find_shared_domain_concepts(
    doc_summaries: list[dict[str, Any]],
) -> tuple[list[str], dict[str, dict[str, ChunkRecord]], set[str]]:
    """Backward-compatible wrapper returning ``(top_labels, top_concept_chunks, all_shared_tokens)``."""

    top_labels, _, all_concept_chunks, all_shared_tokens = _analyze_shared_domain_concepts(doc_summaries)
    return top_labels, {label: all_concept_chunks[label] for label in top_labels}, all_shared_tokens


def _build_extractive_comparison(
    doc_summaries: list[dict[str, Any]],
    unified_chunks: list[ChunkRecord],
    chunk_to_unified_idx: dict[str, int],
    shared_concepts: list[str] | None = None,
    concept_chunks: dict[str, dict[str, ChunkRecord]] | None = None,
    all_shared_tokens: set[str] | None = None,
) -> tuple[list[str], list[str], str]:
    """Build deterministic similarities, differences, and comparison summary from retrieved evidence."""

    doc_term_sets: dict[str, set[str]] = {}
    doc_term_counts: dict[str, Counter] = {}
    doc_best_chunk: dict[tuple[str, str], ChunkRecord] = {}

    for summary in doc_summaries:
        doc_id = summary["document_id"]
        counter: Counter = Counter()
        for chunk, _ in summary["_selected_chunks"]:
            toks = [t for t in _tokenize(chunk.text, for_similarity=True) if t not in _BROAD_SIMILARITY_TERMS]
            counter.update(toks)
            for tok in set(toks):
                doc_best_chunk.setdefault((doc_id, tok), chunk)
        doc_term_counts[doc_id] = counter
        doc_term_sets[doc_id] = set(counter.keys())

    concepts = shared_concepts if shared_concepts is not None else []
    c_chunks = concept_chunks if concept_chunks is not None else {}

    # Build strict exclusion set from ALL shared concepts/tokens (before top-six display limit).
    shared_excluded_tokens: set[str] = set(all_shared_tokens or set())
    for concept in concepts:
        low = concept.lower()
        shared_excluded_tokens.add(low)
        shared_excluded_tokens.update(low.split())
        if low == "llms":
            shared_excluded_tokens.update({"llm", "llms"})
        elif low == "embeddings":
            shared_excluded_tokens.update({"embedding", "embeddings"})

    similarities: list[str] = []
    if len(concepts) >= 2:
        cite_nums: list[int] = []
        for summary in doc_summaries:
            doc_id = summary["document_id"]
            for concept in concepts:
                ch = c_chunks.get(concept, {}).get(doc_id)
                if ch and ch.chunk_id in chunk_to_unified_idx:
                    num = chunk_to_unified_idx[ch.chunk_id]
                    if num not in cite_nums:
                        cite_nums.append(num)
                    break
        cite_suffix = " " + " ".join(f"[{n}]" for n in cite_nums) if cite_nums else ""
        similarities.append(
            f"Shared domain concepts supported across the selected documents: {', '.join(concepts)}{cite_suffix}."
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
            (doc_term_sets[doc_id] - other_terms - shared_excluded_tokens),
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


_NO_SIMILARITIES_DENIAL_RE = re.compile(
    r"[^.\n]*(?:\bno\s+meaningful\s+(?:content\s+)?similarities\b|\bno\s+significant\s+(?:content\s+)?similarities\b|"
    r"\bdo(?:es)?\s+not\s+share\s+(?:any\s+)?meaningful\s+similarities\b)[^.\n]*\.?",
    re.IGNORECASE,
)


def _compute_distinct_doc_terms(
    doc_summaries: list[dict[str, Any]],
    shared_excluded_tokens: set[str],
    *,
    limit: int = 5,
) -> tuple[dict[str, list[str]], dict[tuple[str, str], ChunkRecord]]:
    doc_term_sets: dict[str, set[str]] = {}
    doc_term_counts: dict[str, Counter] = {}
    doc_best_chunk: dict[tuple[str, str], ChunkRecord] = {}

    for summary in doc_summaries:
        doc_id = summary["document_id"]
        counter: Counter = Counter()
        for chunk, _ in summary["_selected_chunks"]:
            toks = [t for t in _tokenize(chunk.text, for_similarity=True) if t not in _BROAD_SIMILARITY_TERMS]
            counter.update(toks)
            for tok in set(toks):
                doc_best_chunk.setdefault((doc_id, tok), chunk)
        doc_term_counts[doc_id] = counter
        doc_term_sets[doc_id] = set(counter.keys())

    distinct_by_doc: dict[str, list[str]] = {}
    for summary in doc_summaries:
        doc_id = summary["document_id"]
        other_terms: set[str] = set()
        for other_id, tset in doc_term_sets.items():
            if other_id != doc_id:
                other_terms.update(tset)
        distinct_by_doc[doc_id] = sorted(
            (doc_term_sets[doc_id] - other_terms - shared_excluded_tokens),
            key=lambda t: (doc_term_counts[doc_id][t], t),
            reverse=True,
        )[:limit]
    return distinct_by_doc, doc_best_chunk


def _reconcile_comparison_similarities(
    text: str,
    similarities: list[str],
    *,
    has_meaningful_similarities: bool,
) -> str:
    """Keep generated comparison narrative aligned with verified shared-concept analysis.

    Never alters or hides invalid LLM citations; only resolves direct contradiction when the
    LLM falsely denies verified shared concepts.
    """

    if not text or not has_meaningful_similarities or not similarities:
        return text
    if not _NO_SIMILARITIES_DENIAL_RE.search(text):
        return text
    verified_line = similarities[0]
    cleaned = _NO_SIMILARITIES_DENIAL_RE.sub(verified_line, text, count=1)
    # Remove any remaining duplicate false denial sentences.
    cleaned = _NO_SIMILARITIES_DENIAL_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _build_comparison_prompt(
    doc_summaries: list[dict[str, Any]],
    unified_chunks: list[ChunkRecord],
    focus_query: str | None = None,
    has_missing_aspects: bool = False,
    has_meaningful_similarities: bool = True,
    shared_concepts: list[str] | None = None,
    shared_concept_evidence: list[dict[str, Any]] | None = None,
    doc_distinct_terms: dict[str, list[str]] | None = None,
) -> str:
    max_cite = len(unified_chunks)
    doc_labels = {s["document_id"]: f"D{i}" for i, s in enumerate(doc_summaries, start=1)}
    doc_names = ", ".join(
        f"{doc_labels[s['document_id']]}={s['source_filename']} ({s['document_type'].replace('_', ' ')})"
        for s in doc_summaries
    )
    focus_line = f"\nFocus question: {focus_query.strip()}\n" if focus_query and focus_query.strip() else "\n"
    # Compact block headers and cap per-excerpt length only inside large comparison prompts so
    # local LLMs stay within default context windows without altering stored chunks or citations.
    excerpt_char_cap = 320 if max_cite > 12 else None
    evidence_blocks: list[str] = []
    for idx, chunk in enumerate(unified_chunks, start=1):
        label = doc_labels.get(chunk.document_id, chunk.source_filename)
        body = sanitize_prompt_text(chunk.text)
        body = " ".join(body.split())
        if excerpt_char_cap is not None and len(body) > excerpt_char_cap:
            body = _snippet(body, max_chars=excerpt_char_cap, strip_source_citations=False)
        evidence_blocks.append(f"[{idx}] {label} p.{chunk.page_number}\n{body}")
    missing_clause = (
        "If an applicable aspect is absent from the excerpts, write 'Not specified in the retrieved evidence.' "
        if has_missing_aspects
        else "All applicable categories have retrieved evidence below; do NOT append 'Not specified in the retrieved evidence.' boilerplate. "
    )

    guidance_sections: list[str] = []
    if has_meaningful_similarities and shared_concepts:
        similarity_clause = (
            "IMPORTANT: Meaningful shared technical concepts were verified across the selected documents below. "
            "Include a 'Similarities' section that explicitly acknowledges these shared technical concepts and cites "
            "their supporting excerpts using [n]. "
            f"Do NOT write '{NO_SIMILARITIES_MESSAGE}' or claim the documents share no meaningful similarities. "
            "Do NOT report generic words such as system, information, work, analysis, results, prompt, models, generated, "
            "support, performance, or broad terms like legal as similarities. "
            "Keep document-specific differences strictly separate: do NOT list any shared concept below as unique to one document. "
        )
        concept_lines = []
        if shared_concept_evidence:
            for item in shared_concept_evidence:
                support_parts = [
                    f"{sup['source']} [{sup['citation_number']}] (p.{sup['page_number']})"
                    for sup in item.get("supports", [])
                ]
                suffix = f": {'; '.join(support_parts)}" if support_parts else ""
                concept_lines.append(f"- {item['concept']}{suffix}")
        else:
            concept_lines = [f"- {concept}" for concept in shared_concepts]
        guidance_sections.append(
            "Verified Shared Technical Concepts (supported in multiple documents):\n" + "\n".join(concept_lines)
        )
    elif has_meaningful_similarities:
        similarity_clause = (
            "Do NOT report generic words such as system, information, work, analysis, results, prompt, models, generated, "
            "support, performance, or broad terms like legal as similarities. "
        )
    else:
        similarity_clause = (
            f"IMPORTANT: No meaningful content similarities were identified across these documents. "
            f"Do NOT open by claiming the documents share general similarities; state explicitly: '{NO_SIMILARITIES_MESSAGE}' "
        )

    if doc_distinct_terms:
        diff_lines = [
            f"- {s['source_filename']}: {', '.join(doc_distinct_terms[s['document_id']])}"
            for s in doc_summaries
            if doc_distinct_terms.get(s["document_id"])
        ]
        if diff_lines:
            guidance_sections.append(
                "Document-Specific Distinct Terms (keep separate from shared concepts above):\n" + "\n".join(diff_lines)
            )

    guidance_block = ("\n\n" + "\n\n".join(guidance_sections)) if guidance_sections else ""
    return (
        f"Compare the following documents: {doc_names}.{focus_line}"
        "Use ONLY the numbered evidence excerpts below. Clearly attribute every statement to its document. "
        "Respect each document's type: use objectives/methodologies/findings/limitations/conclusions for research papers "
        "and role objectives/responsibilities/qualifications/working requirements for job descriptions. "
        "If an aspect does not apply to a document type, write 'Not applicable to this document type.' "
        f"{missing_clause}"
        f"{similarity_clause}"
        "Do not invent information. "
        f"ONLY use citation markers from [1] to [{max_cite}]. Never cite any number above [{max_cite}] or below [1]. "
        "Cite each claim once inline using [n]. Do not repeat citations at the end of a paragraph if already cited inline."
        f"{guidance_block}\n\n"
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

    # Find full-document shared technical concepts and ensure supporting chunks for ALL of them
    # are present in the unified citation pool before constructing both prompt and extractive output.
    shared_concepts, all_shared_concepts, all_concept_chunks, all_shared_tokens = _analyze_shared_domain_concepts(doc_summaries)
    concept_chunks = {label: all_concept_chunks[label] for label in shared_concepts}
    for summary in doc_summaries:
        doc_id = summary["document_id"]
        for concept in all_shared_concepts:
            ch = all_concept_chunks.get(concept, {}).get(doc_id)
            if ch and ch.chunk_id not in chunk_to_unified_idx:
                idx = len(unified_chunks) + 1
                unified_chunks.append(ch)
                chunk_to_unified_idx[ch.chunk_id] = idx
                unified_citations.append(_format_citation_entry(idx, ch, 0.5))

    similarities, differences, fallback_text = _build_extractive_comparison(
        doc_summaries,
        unified_chunks,
        chunk_to_unified_idx,
        shared_concepts=shared_concepts,
        concept_chunks=concept_chunks,
        all_shared_tokens=all_shared_tokens,
    )

    shared_concept_evidence: list[dict[str, Any]] = []
    for concept in all_shared_concepts:
        supports: list[dict[str, Any]] = []
        for summary in doc_summaries:
            doc_id = summary["document_id"]
            ch = all_concept_chunks.get(concept, {}).get(doc_id)
            if ch and ch.chunk_id in chunk_to_unified_idx:
                supports.append(
                    {
                        "document_id": doc_id,
                        "source": summary["source_filename"],
                        "citation_number": chunk_to_unified_idx[ch.chunk_id],
                        "page_number": ch.page_number,
                    }
                )
        shared_concept_evidence.append({"concept": concept, "supports": supports})

    prompt_excluded_tokens: set[str] = set(all_shared_tokens)
    for concept in all_shared_concepts:
        low = concept.lower()
        prompt_excluded_tokens.add(low)
        prompt_excluded_tokens.update(low.split())
        if low == "llms":
            prompt_excluded_tokens.update({"llm", "llms"})
        elif low == "embeddings":
            prompt_excluded_tokens.update({"embedding", "embeddings"})
    doc_distinct_terms, _ = _compute_distinct_doc_terms(doc_summaries, prompt_excluded_tokens)

    has_missing_aspects = any(
        not entry.get("found") and entry.get("status") != "not_applicable"
        for row in comparison_matrix
        for entry in row["entries"].values()
    )
    has_meaningful_similarities = len(all_shared_concepts) >= 2
    prompt = _build_comparison_prompt(
        doc_summaries,
        unified_chunks,
        focus_query=focus_query,
        has_missing_aspects=has_missing_aspects,
        has_meaningful_similarities=has_meaningful_similarities,
        shared_concepts=all_shared_concepts,
        shared_concept_evidence=shared_concept_evidence,
        doc_distinct_terms=doc_distinct_terms,
    )
    raw_comparison_summary, generation_mode = service.answer_generator.generate_from_prompt(prompt, fallback_text)
    comparison_summary = deduplicate_citations(raw_comparison_summary)
    if generation_mode != "extractive":
        comparison_summary = _reconcile_comparison_similarities(
            comparison_summary,
            similarities,
            has_meaningful_similarities=has_meaningful_similarities,
        )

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

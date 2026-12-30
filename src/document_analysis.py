from __future__ import annotations

from collections import Counter
import re
from typing import Any

from models import ChunkRecord
from verification import verify_answer as run_answer_verification


NOT_SPECIFIED_MESSAGE = "Not specified in the retrieved evidence."

COMPARISON_ASPECTS: tuple[str, ...] = (
    "objectives",
    "methodologies",
    "findings",
    "limitations",
    "conclusions",
)

ASPECT_LABELS: dict[str, str] = {
    "objectives": "Objectives",
    "methodologies": "Methodologies",
    "findings": "Findings",
    "limitations": "Limitations",
    "conclusions": "Conclusions",
}

_ASPECT_QUERIES: dict[str, str] = {
    "objectives": "objective goal aim purpose motivation problem statement",
    "methodologies": "methodology method approach architecture framework algorithm dataset experiment procedure",
    "findings": "findings results evaluation metrics accuracy performance outcome observed",
    "limitations": "limitations constraints weakness drawback challenge caveat gap future threat unable",
    "conclusions": "conclusion summary future work recommendation takeaway overall",
}

_ASPECT_CUES: dict[str, set[str]] = {
    "objectives": {
        "objective", "objectives", "goal", "goals", "aim", "aims", "purpose",
        "motivation", "propose", "proposed", "problem", "address", "addresses",
        "designed", "intended", "target", "targets", "scope",
    },
    "methodologies": {
        "method", "methods", "methodology", "approach", "architecture", "framework",
        "algorithm", "pipeline", "model", "dataset", "experiment", "experiments",
        "procedure", "technique", "implementation", "retrieval", "training", "design",
        "workflow", "system", "testing", "analysis",
    },
    "findings": {
        "finding", "findings", "result", "results", "outcome", "outcomes",
        "evaluation", "metric", "metrics", "accuracy", "precision", "recall",
        "f1", "mrr", "score", "performance", "improved", "achieved", "observed",
        "shows", "showed", "demonstrates", "demonstrated", "concluded", "latency",
        "indicates", "indicated", "significant", "outperforms", "reduction",
    },
    "limitations": {
        "limitation", "limitations", "constraint", "constraints", "weakness",
        "weaknesses", "drawback", "drawbacks", "challenge", "challenges",
        "caveat", "caveats", "gap", "gaps", "shortcoming", "restricted",
        "limited", "cannot", "unable", "threat", "threats", "risk", "risks",
        "insufficient", "bias", "bottleneck", "overhead", "sensitive",
    },
    "conclusions": {
        "conclusion", "conclusions", "conclude", "concluded", "summary",
        "summarize", "takeaway", "takeaways", "recommend", "recommendation",
        "recommendations", "future", "overall", "therefore", "thus", "finally",
        "demonstrates", "promising", "direction", "directions", "closing",
    },
}

_WORD_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "about", "that", "this", "these", "those", "it", "its", "or", "and",
    "but", "if", "then", "than", "so", "such", "also", "only", "very",
    "has", "have", "had", "do", "does", "did", "will", "would", "can",
    "could", "should", "may", "might", "must", "we", "you", "they", "their",
    "our", "using", "used", "use", "based", "paper", "document", "section",
    "page", "retrieved", "evidence", "text", "notes", "more", "most", "both",
    "each", "other", "between", "while", "during", "when", "where", "which",
    "what", "how", "why", "who", "however", "therefore", "thus", "table", "figure",
}


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _WORD_RE.findall(text) if len(tok) >= 3 and tok.lower() not in _STOPWORDS]


def _snippet(text: str, max_chars: int = 240) -> str:
    compact = " ".join((text or "").split()).strip()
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


def retrieve_document_aspect_evidence(
    service: Any,
    doc_chunks: list[ChunkRecord],
    *,
    focus_query: str | None = None,
    max_per_aspect: int = 2,
) -> dict[str, list[dict[str, Any]]]:
    """Retrieve aspect-specific evidence strictly from one document's chunks.

    Requires at least one explicit aspect cue match in a chunk before attributing it
    to an aspect so missing sections (e.g., absent limitations or conclusions) are
    honestly reported as not specified rather than fabricated.
    """

    aspect_evidence: dict[str, list[dict[str, Any]]] = {}
    for aspect in COMPARISON_ASPECTS:
        cues = _ASPECT_CUES[aspect]
        aspect_query = _ASPECT_QUERIES[aspect]
        if focus_query and focus_query.strip():
            aspect_query = f"{focus_query.strip()} {aspect_query}"
        scores = _document_scoped_scores(service, doc_chunks, aspect_query)

        candidates: list[dict[str, Any]] = []
        for chunk in doc_chunks:
            chunk_tokens = set(_WORD_RE.findall(chunk.text.lower()))
            matched_cues = sorted(chunk_tokens & cues)
            if not matched_cues:
                continue
            sc = scores.get(chunk.chunk_id, {"dense_score": 0.0, "bm25_score": 0.0, "hybrid_score": 0.0})
            aspect_rank_score = sc["hybrid_score"] + min(0.6, 0.15 * len(matched_cues))
            candidates.append(
                {
                    "chunk": chunk,
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "source": chunk.source_filename,
                    "page_number": chunk.page_number,
                    "text": chunk.text,
                    "score": round(float(aspect_rank_score), 4),
                    "dense_score": round(float(sc["dense_score"]), 4),
                    "bm25_score": round(float(sc["bm25_score"]), 4),
                    "matched_cues": matched_cues,
                }
            )

        candidates.sort(key=lambda item: (item["score"], len(item["matched_cues"]), -item["chunk"].chunk_index), reverse=True)
        aspect_evidence[aspect] = candidates[:max_per_aspect]

    return aspect_evidence


def _select_summary_chunks(
    doc_chunks: list[ChunkRecord],
    aspect_evidence: dict[str, list[dict[str, Any]]],
    max_chunks: int,
) -> list[tuple[ChunkRecord, float]]:
    ordered = sorted(doc_chunks, key=lambda c: (c.chunk_index, c.chunk_id))
    selected: dict[str, tuple[ChunkRecord, float]] = {}

    if ordered:
        selected[ordered[0].chunk_id] = (ordered[0], 1.0)
    for aspect in COMPARISON_ASPECTS:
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


def _build_summary_prompt(source_filename: str, selected: list[tuple[ChunkRecord, float]]) -> str:
    context_lines = [
        f"[{idx}] source={chunk.source_filename}; chunk_id={chunk.chunk_id}; page={chunk.page_number}\n{chunk.text}"
        for idx, (chunk, _) in enumerate(selected, start=1)
    ]
    return (
        f"Summarize the document '{source_filename}' using ONLY the numbered evidence excerpts below. "
        "Cover objectives, methodology, findings, limitations, and conclusions ONLY when explicitly present. "
        "If an aspect is absent, write 'Not specified in the retrieved evidence.' "
        "Do not invent facts, metrics, or details. Cite every factual claim using [n] notation.\n\n"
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
    registry_record = service.registry.documents.get(document_id)
    page_numbers = [c.page_number for c in doc_chunks if c.page_number is not None]
    page_count = registry_record.page_count if (registry_record and registry_record.page_count is not None) else (
        max(page_numbers) if page_numbers else None
    )

    aspect_evidence = retrieve_document_aspect_evidence(service, doc_chunks, focus_query=focus_query, max_per_aspect=2)
    selected = _select_summary_chunks(doc_chunks, aspect_evidence, max_chunks=max(1, top_k))
    chunk_records = [chunk for chunk, _ in selected]
    chunk_to_idx = {chunk.chunk_id: idx for idx, (chunk, _) in enumerate(selected, start=1)}

    citations = [_format_citation_entry(idx, chunk, score) for idx, (chunk, score) in enumerate(selected, start=1)]
    fallback_summary = _build_extractive_summary(selected)
    prompt = _build_summary_prompt(first_chunk.source_filename, selected)
    summary_text, generation_mode = service.answer_generator.generate_from_prompt(prompt, fallback_summary)

    verification = run_answer_verification(
        summary_text,
        chunk_records,
        supported_threshold=service.config.verification_supported_threshold,
        partial_threshold=service.config.verification_partial_threshold,
        min_support_ratio=service.config.verification_min_support_ratio,
    ).to_dict()

    formatted_aspects: dict[str, dict[str, Any]] = {}
    for aspect in COMPARISON_ASPECTS:
        items = aspect_evidence.get(aspect, [])
        if not items:
            formatted_aspects[aspect] = {
                "found": False,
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
            "summary": " ".join(parts),
            "evidence": ev_list,
            "citations": aspect_cites,
        }

    return {
        "document_id": document_id,
        "source_filename": first_chunk.source_filename,
        "source_type": first_chunk.source_type,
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
            toks = _tokenize(chunk.text)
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
        key=lambda t: (term_doc_presence[t], sum(doc_term_counts[d][t] for d in doc_term_counts), t),
        reverse=True,
    )

    similarities: list[str] = []
    if shared_terms:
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
            f"Shared concepts appearing across the retrieved document excerpts include: {', '.join(top_shared)}{cite_suffix}."
        )
    else:
        similarities.append("No strong shared lexical concepts were found across the retrieved document excerpts.")

    # Also note aspects where all selected documents provide evidence vs. lack it.
    for aspect in COMPARISON_ASPECTS:
        found_docs = [s for s in doc_summaries if s["aspects"][aspect]["found"]]
        if len(found_docs) == len(doc_summaries):
            aspect_cites: list[int] = []
            for s in found_docs:
                ev = s["_aspect_raw"].get(aspect, [])
                if ev and ev[0]["chunk_id"] in chunk_to_unified_idx:
                    n = chunk_to_unified_idx[ev[0]["chunk_id"]]
                    if n not in aspect_cites:
                        aspect_cites.append(n)
            cite_suffix = " " + " ".join(f"[{n}]" for n in aspect_cites) if aspect_cites else ""
            similarities.append(
                f"All selected documents contain retrieved evidence related to {ASPECT_LABELS[aspect].lower()}{cite_suffix}."
            )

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

        missing_aspects = [ASPECT_LABELS[a] for a in COMPARISON_ASPECTS if not summary["aspects"][a]["found"]]
        if missing_aspects:
            differences.append(
                f"{summary['source_filename']} had no explicit retrieved evidence for: {', '.join(missing_aspects)}."
            )

    if not differences:
        differences.append("No major lexical or aspect-coverage differences were detected in the retrieved excerpts.")

    summary_parts = similarities + differences
    return similarities, differences, " ".join(summary_parts)


def _build_comparison_prompt(
    doc_summaries: list[dict[str, Any]],
    unified_chunks: list[ChunkRecord],
    focus_query: str | None = None,
) -> str:
    doc_names = ", ".join(s["source_filename"] for s in doc_summaries)
    focus_line = f"\nFocus question: {focus_query.strip()}\n" if focus_query and focus_query.strip() else "\n"
    evidence_blocks = [
        f"[{idx}] source={chunk.source_filename}; document_id={chunk.document_id}; chunk_id={chunk.chunk_id}; page={chunk.page_number}\n{chunk.text}"
        for idx, chunk in enumerate(unified_chunks, start=1)
    ]
    return (
        f"Compare the following documents: {doc_names}.{focus_line}"
        "Use ONLY the numbered evidence excerpts below. Clearly attribute every statement to its document. "
        "Describe similarities and differences across objectives, methodologies, findings, limitations, and conclusions "
        "only where explicitly supported. If a document lacks evidence for an aspect, write "
        "'Not specified in the retrieved evidence.' Do not invent information. Cite every claim using [n] notation.\n\n"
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
        for aspect in COMPARISON_ASPECTS:
            for item in summary["_aspect_raw"].get(aspect, []):
                chunk = item["chunk"]
                if chunk.chunk_id in chunk_to_unified_idx:
                    continue
                idx = len(unified_chunks) + 1
                unified_chunks.append(chunk)
                chunk_to_unified_idx[chunk.chunk_id] = idx
                unified_citations.append(_format_citation_entry(idx, chunk, item["score"]))

    # Build structured aspect comparison matrix with unified [n] citations.
    comparison_matrix: list[dict[str, Any]] = []
    for aspect in COMPARISON_ASPECTS:
        entries: dict[str, dict[str, Any]] = {}
        for summary in doc_summaries:
            doc_id = summary["document_id"]
            raw_items = summary["_aspect_raw"].get(aspect, [])
            if not raw_items:
                entries[doc_id] = {
                    "document_id": doc_id,
                    "source_filename": summary["source_filename"],
                    "found": False,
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
    comparison_summary, generation_mode = service.answer_generator.generate_from_prompt(prompt, fallback_text)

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

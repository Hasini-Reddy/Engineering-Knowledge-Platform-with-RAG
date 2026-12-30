from __future__ import annotations

import json
from pathlib import Path

from rag_service import build_service


EVALUATION_SET = [
    {"query": "How do engineers distinguish turbulence-driven oscillation from controller instability?", "relevant_sources": ["flight_control_manual.txt", "maintenance_discussion_log.txt"]},
    {"query": "What does the manual say about controller response lag?", "relevant_sources": ["flight_control_manual.txt"]},
    {"query": "Which incident concluded turbulence was the primary disturbance source?", "relevant_sources": ["incident_review_notes.txt"]},
    {"query": "Which event showed delayed pitch response without strong turbulence markers?", "relevant_sources": ["incident_review_notes.txt"]},
    {"query": "What checklist signals help distinguish turbulence-induced motion from control-law degradation?", "relevant_sources": ["maintenance_discussion_log.txt"]},
    {"query": "When should actuator lag be flagged for follow-up?", "relevant_sources": ["maintenance_discussion_log.txt", "flight_control_manual.txt"]},
    {"query": "What sources mention source traceability in reporting?", "relevant_sources": ["maintenance_discussion_log.txt"]},
    {"query": "How should engineers validate AI generated summaries?", "relevant_sources": ["flight_control_manual.txt"]},
    {"query": "What are the signs of controller lag in pitch response?", "relevant_sources": ["flight_control_manual.txt", "incident_review_notes.txt"]},
    {"query": "Which incident involved noisy sensor inputs causing incorrect classification risk?", "relevant_sources": ["incident_review_notes.txt"]},
    {"query": "What data should be compared when analyzing actuator deflection timing?", "relevant_sources": ["flight_control_manual.txt"]},
    {"query": "Where are vertical acceleration peaks used in review?", "relevant_sources": ["maintenance_discussion_log.txt", "incident_review_notes.txt"]},
    {"query": "What conditions suggest an event should be escalated for root-cause review?", "relevant_sources": ["flight_control_manual.txt"]},
    {"query": "Which notes talk about turbulence-induced motion?", "relevant_sources": ["maintenance_discussion_log.txt"]},
    {"query": "Which record describes autopilot correction with delayed pitch response?", "relevant_sources": ["incident_review_notes.txt"]},
    {"query": "What does the manual say about disturbance-driven oscillation?", "relevant_sources": ["flight_control_manual.txt"]},
    {"query": "How can rate limit events be used during analysis?", "relevant_sources": ["flight_control_manual.txt"]},
    {"query": "Which document asks for draft paragraph generation support?", "relevant_sources": ["maintenance_discussion_log.txt"]},
    {"query": "What indicates actuator response remained aligned with command signals?", "relevant_sources": ["incident_review_notes.txt"]},
    {"query": "What engineering standards should AI outputs be checked against?", "relevant_sources": ["flight_control_manual.txt"]},
]


def run_evaluation(top_k: int = 5, retrieval_mode: str | None = None) -> dict:
    service = build_service()
    report = service.evaluate(EVALUATION_SET, top_k=top_k, retrieval_mode=retrieval_mode)
    reports_dir = service.config.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_comparison(top_k: int = 5) -> dict:
    service = build_service()
    report = service.compare_retrieval_modes(EVALUATION_SET, top_k=top_k)
    reports_dir = service.config.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "adaptive_comparison_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

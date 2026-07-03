from __future__ import annotations

from dataclasses import dataclass

from rag_pipeline import EngineeringRAG


@dataclass
class EvalCase:
    query: str
    expected_source: str


EVAL_SET = [
    EvalCase(
        query="How do engineers distinguish turbulence-driven oscillation from controller instability?",
        expected_source="flight_control_manual.txt",
    ),
    EvalCase(
        query="Which incident mentions delayed pitch response without turbulence markers?",
        expected_source="incident_review_notes.txt",
    ),
    EvalCase(
        query="What checklist items should analysts use for actuator lag review?",
        expected_source="maintenance_discussion_log.txt",
    ),
]


def main() -> None:
    rag = EngineeringRAG()
    hits = 0
    for case in EVAL_SET:
        results = rag.retrieve(case.query, top_k=3)
        sources = [result["source"] for result in results]
        hit = case.expected_source in sources
        hits += int(hit)
        print(f"Query: {case.query}")
        print(f"Expected: {case.expected_source}")
        print(f"Retrieved: {sources}")
        print(f"Hit: {hit}")
        print("-" * 60)

    total = len(EVAL_SET)
    print(f"Retrieval hit rate: {hits}/{total} = {hits / total:.2%}")


if __name__ == "__main__":
    main()

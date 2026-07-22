from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_service import build_service


def test_conversation_memory_returns_conversation_id_and_turns() -> None:
    service = build_service()
    first = service.ask("What does the manual say about controller response lag?", top_k=2)
    second = service.ask("What about the checklist items?", top_k=2, conversation_id=first["conversation_id"])

    assert first["conversation_id"]
    assert second["conversation_id"] == first["conversation_id"]
    assert len(second["conversation_turns"]) >= 2

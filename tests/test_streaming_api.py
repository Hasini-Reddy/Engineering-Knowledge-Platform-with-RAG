from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fastapi.testclient import TestClient

from api import create_app


def test_streaming_endpoint_emits_metadata_delta_and_done() -> None:
    client = TestClient(create_app())
    with client.stream(
        "POST",
        "/api/ask-stream",
        json={"question": "What does the manual say about controller response lag?", "top_k": 2},
    ) as response:
        body = "".join(response.iter_text())

    assert response.status_code == 200
    assert "event: metadata" in body
    assert "event: delta" in body
    assert "event: done" in body

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from config import AppConfig
from models import DocumentRecord
from pdf_utils import sha256_bytes


class DocumentRegistry:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.registry_path = self.config.index_dir / "documents.json"
        self.config.index_dir.mkdir(parents=True, exist_ok=True)
        self.documents = self._load()

    def _load(self) -> dict[str, DocumentRecord]:
        if not self.registry_path.exists():
            return {}
        payload = json.loads(self.registry_path.read_text(encoding="utf-8"))
        return {key: DocumentRecord(**value) for key, value in payload.items()}

    def save(self) -> None:
        payload = {key: value.to_dict() for key, value in self.documents.items()}
        self.registry_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def upsert_uploaded(self, filename: str, source_path: Path, sha256: str, page_count: int | None) -> DocumentRecord:
        document_id = source_path.stem
        record = DocumentRecord(
            document_id=document_id,
            source_filename=filename,
            source_path=str(source_path),
            source_type="pdf",
            sha256=sha256,
            page_count=page_count,
            uploaded_at=datetime.now(timezone.utc).isoformat(),
            is_uploaded=True,
        )
        self.documents[document_id] = record
        self.save()
        return record

    def list_uploaded(self) -> list[DocumentRecord]:
        return sorted((doc for doc in self.documents.values() if doc.is_uploaded), key=lambda doc: doc.source_filename)

    def clear_uploaded(self) -> None:
        keys = [key for key, doc in self.documents.items() if doc.is_uploaded]
        for key in keys:
            self.documents.pop(key, None)
        self.save()

    def find_duplicate(self, payload: bytes) -> DocumentRecord | None:
        digest = sha256_bytes(payload)
        for record in self.documents.values():
            if record.sha256 == digest:
                return record
        return None

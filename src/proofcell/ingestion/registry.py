"""SHA-256 deduplication and document versioning.

doc_id  = stable UUID5 of the logical source path (same file path -> same doc_id forever)
version = increments when the bytes at that path change
duplicate_of = set when identical bytes were already ingested under another path
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

NAMESPACE = uuid.UUID("6f3c1d2e-9a7b-4c5d-8e1f-0a2b3c4d5e6f")


def doc_id_for(logical_key: str) -> str:
    return str(uuid.uuid5(NAMESPACE, logical_key))


class DocumentRegistry:
    def __init__(self, db_path: Path | str = ":memory:"):
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS documents (doc_id TEXT NOT NULL, version INTEGER NOT NULL, "
            "sha256 TEXT NOT NULL, logical_key TEXT NOT NULL, ingested_at TEXT NOT NULL, "
            "PRIMARY KEY (doc_id, version))")
        self.conn.execute("CREATE INDEX IF NOT EXISTS ix_sha ON documents(sha256)")
        self.conn.commit()

    def register(self, logical_key: str, sha256: str) -> tuple[str, int, str | None]:
        """Return (doc_id, version, duplicate_of)."""
        doc_id = doc_id_for(logical_key)
        same = self.conn.execute("SELECT version FROM documents WHERE doc_id=? AND sha256=?", (doc_id, sha256)).fetchone()
        if same:
            return doc_id, same[0], None
        twin = self.conn.execute("SELECT doc_id FROM documents WHERE sha256=? AND doc_id<>? LIMIT 1",
                                 (sha256, doc_id)).fetchone()
        last = self.conn.execute("SELECT MAX(version) FROM documents WHERE doc_id=?", (doc_id,)).fetchone()[0]
        version = (last or 0) + 1
        self.conn.execute("INSERT INTO documents VALUES (?,?,?,?,?)",
                          (doc_id, version, sha256, logical_key, datetime.now(UTC).isoformat(timespec="seconds")))
        self.conn.commit()
        return doc_id, version, twin[0] if twin else None

    def close(self) -> None:
        self.conn.close()

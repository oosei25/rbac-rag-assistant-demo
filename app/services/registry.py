from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


SCHEMA_VERSION = 1
DOCUMENT_STATUSES = {"pending", "processing", "ready", "failed", "deleted"}


class DuplicateDocumentError(RuntimeError):
    pass


@dataclass(frozen=True)
class DocumentRecord:
    id: str
    original_filename: str
    stored_filename: str
    media_type: str
    department: str
    sensitivity: str
    uploaded_by: str
    uploaded_at: str
    updated_at: str
    content_hash: str
    status: str
    chunk_count: int
    storage_path: str
    version: int
    error_message: str | None
    title: str
    preview: str
    source_kind: str


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DocumentRegistry:
    """SQLite source of truth for uploaded document lifecycle metadata."""

    def __init__(self, database_path: Path | str):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            current_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if current_version > SCHEMA_VERSION:
                raise RuntimeError("Document registry schema is newer than this application")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    original_filename TEXT NOT NULL,
                    stored_filename TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    department TEXT NOT NULL,
                    sensitivity TEXT NOT NULL,
                    uploaded_by TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN ('pending', 'processing', 'ready', 'failed', 'deleted')
                    ),
                    chunk_count INTEGER NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
                    storage_path TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1),
                    error_message TEXT,
                    title TEXT NOT NULL,
                    preview TEXT NOT NULL DEFAULT '',
                    source_kind TEXT NOT NULL DEFAULT 'uploaded'
                );

                CREATE INDEX IF NOT EXISTS idx_documents_scope
                    ON documents(department, sensitivity, status);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_active_duplicate
                    ON documents(department, sensitivity, content_hash)
                    WHERE source_kind = 'uploaded' AND status != 'deleted';
                """
            )
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @staticmethod
    def _record(row: sqlite3.Row | None) -> DocumentRecord | None:
        return DocumentRecord(**dict(row)) if row is not None else None

    def create(
        self,
        *,
        document_id: str,
        original_filename: str,
        stored_filename: str,
        media_type: str,
        department: str,
        sensitivity: str,
        uploaded_by: str,
        content_hash: str,
        storage_path: str,
        title: str,
        preview: str = "",
    ) -> DocumentRecord:
        timestamp = _utc_now()
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO documents (
                        id, original_filename, stored_filename, media_type,
                        department, sensitivity, uploaded_by, uploaded_at,
                        updated_at, content_hash, status, chunk_count,
                        storage_path, version, error_message, title, preview,
                        source_kind
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?, 1, NULL, ?, ?, 'uploaded')
                    """,
                    (
                        document_id,
                        original_filename,
                        stored_filename,
                        media_type,
                        department,
                        sensitivity,
                        uploaded_by,
                        timestamp,
                        timestamp,
                        content_hash,
                        storage_path,
                        title,
                        preview,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateDocumentError("An identical active document exists") from exc
        record = self.get(document_id)
        if record is None:  # pragma: no cover - defensive database invariant
            raise RuntimeError("Document record was not persisted")
        return record

    def get(self, document_id: str, *, include_deleted: bool = False) -> DocumentRecord | None:
        query = "SELECT * FROM documents WHERE id = ?"
        params: tuple[str, ...] = (document_id,)
        if not include_deleted:
            query += " AND status != 'deleted'"
        with self._connect() as connection:
            return self._record(connection.execute(query, params).fetchone())

    def find_duplicate(
        self, department: str, sensitivity: str, content_hash: str
    ) -> DocumentRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM documents
                WHERE department = ? AND sensitivity = ? AND content_hash = ?
                  AND source_kind = 'uploaded' AND status != 'deleted'
                ORDER BY uploaded_at LIMIT 1
                """,
                (department, sensitivity, content_hash),
            ).fetchone()
        return self._record(row)

    def list_for_departments(self, departments: Iterable[str]) -> list[DocumentRecord]:
        scopes = sorted(set(departments))
        if not scopes:
            return []
        placeholders = ",".join("?" for _ in scopes)
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM documents
                WHERE department IN ({placeholders}) AND status != 'deleted'
                ORDER BY uploaded_at DESC, id
                """,
                scopes,
            ).fetchall()
        return [self._record(row) for row in rows if row is not None]

    def update_status(
        self,
        document_id: str,
        status: str,
        *,
        chunk_count: int | None = None,
        error_message: str | None = None,
        preview: str | None = None,
        title: str | None = None,
    ) -> DocumentRecord:
        if status not in DOCUMENT_STATUSES:
            raise ValueError(f"Unsupported document status: {status}")
        assignments = ["status = ?", "updated_at = ?", "error_message = ?"]
        values: list[object] = [status, _utc_now(), error_message]
        if chunk_count is not None:
            assignments.append("chunk_count = ?")
            values.append(max(0, int(chunk_count)))
        if preview is not None:
            assignments.append("preview = ?")
            values.append(preview)
        if title is not None:
            assignments.append("title = ?")
            values.append(title)
        values.append(document_id)
        with self._connect() as connection:
            cursor = connection.execute(
                f"UPDATE documents SET {', '.join(assignments)} WHERE id = ?",
                values,
            )
            if cursor.rowcount != 1:
                raise KeyError(document_id)
        record = self.get(document_id, include_deleted=True)
        if record is None:  # pragma: no cover
            raise KeyError(document_id)
        return record

    def mark_deleted(self, document_id: str) -> DocumentRecord:
        return self.update_status(
            document_id,
            "deleted",
            chunk_count=0,
            error_message=None,
        )


__all__ = [
    "DOCUMENT_STATUSES",
    "DocumentRecord",
    "DocumentRegistry",
    "DuplicateDocumentError",
]

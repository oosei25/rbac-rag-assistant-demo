from __future__ import annotations

import sqlite3

import pytest

from app.services.registry import (
    SCHEMA_VERSION,
    DocumentRegistry,
    DuplicateDocumentError,
)


pytestmark = pytest.mark.unit


def _create(registry: DocumentRegistry, document_id: str = "doc_one"):
    return registry.create(
        document_id=document_id,
        original_filename="handbook.md",
        stored_filename="original.md",
        media_type="text/markdown",
        department="general",
        sensitivity="internal",
        uploaded_by="Emma",
        content_hash="sha256-value",
        storage_path=f"/safe/uploads/{document_id}/original.md",
        title="Handbook",
    )


def test_registry_persists_lifecycle_metadata_and_schema_version(tmp_path):
    database = tmp_path / "registry.sqlite3"
    registry = DocumentRegistry(database)
    created = _create(registry)
    ready = registry.update_status(
        created.id,
        "ready",
        chunk_count=3,
        title="Employee Handbook",
        preview="A short preview",
    )

    reopened = DocumentRegistry(database)
    persisted = reopened.get(created.id)
    with sqlite3.connect(database) as connection:
        version = connection.execute("PRAGMA user_version").fetchone()[0]

    assert persisted == ready
    assert persisted.status == "ready"
    assert persisted.chunk_count == 3
    assert persisted.source_kind == "uploaded"
    assert version == SCHEMA_VERSION


def test_registry_rejects_active_duplicate_but_allows_upload_after_tombstone(tmp_path):
    registry = DocumentRegistry(tmp_path / "registry.sqlite3")
    first = _create(registry)

    with pytest.raises(DuplicateDocumentError):
        _create(registry, "doc_duplicate")

    deleted = registry.mark_deleted(first.id)
    replacement = _create(registry, "doc_replacement")

    assert deleted.status == "deleted"
    assert deleted.chunk_count == 0
    assert registry.get(first.id) is None
    assert registry.get(first.id, include_deleted=True) == deleted
    assert replacement.status == "pending"


def test_registry_listing_is_scoped_and_excludes_deleted_records(tmp_path):
    registry = DocumentRegistry(tmp_path / "registry.sqlite3")
    general = _create(registry)
    finance = registry.create(
        document_id="doc_finance",
        original_filename="forecast.md",
        stored_filename="original.md",
        media_type="text/markdown",
        department="finance",
        sensitivity="internal",
        uploaded_by="Sam",
        content_hash="different-hash",
        storage_path="/safe/uploads/doc_finance/original.md",
        title="Forecast",
    )
    registry.mark_deleted(general.id)

    assert registry.list_for_departments(["general"]) == []
    assert registry.list_for_departments(["finance"]) == [finance]
    assert registry.list_for_departments([]) == []

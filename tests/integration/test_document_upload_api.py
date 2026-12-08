from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.services.documents import DocumentService
from app.services.registry import DocumentRegistry
from app.services.uploads import DocumentLifecycleService


pytestmark = pytest.mark.integration


class MemoryDocumentIndexer:
    def __init__(self):
        self.documents: dict[str, list[dict]] = {}

    def index_document(self, metadata: dict, chunks: list[dict]) -> int:
        document_id = metadata["document_id"]
        self.documents[document_id] = [
            {**metadata, **chunk, "status": "ready"} for chunk in chunks
        ]
        return len(chunks)

    def delete_document(self, document_id: str) -> None:
        self.documents.pop(document_id, None)


@pytest.fixture
def upload_api(tmp_path, monkeypatch):
    data_dir = tmp_path / "bundled"
    data_dir.mkdir()
    upload_dir = tmp_path / "uploads"
    registry = DocumentRegistry(tmp_path / "registry.sqlite3")
    indexer = MemoryDocumentIndexer()
    lifecycle = DocumentLifecycleService(
        registry,
        indexer,
        upload_dir,
        max_upload_bytes=128,
        chunk_size=20,
        chunk_overlap=4,
    )
    documents = DocumentService(
        data_dir,
        registry=registry,
        upload_dir=upload_dir,
    )
    monkeypatch.setattr(main_module, "document_lifecycle_service", lifecycle)
    monkeypatch.setattr(main_module, "document_service", documents)
    return TestClient(main_module.app), registry, indexer


def _upload(client: TestClient, *, auth=("Sam", "financepass"), **overrides):
    filename = overrides.pop("filename", "forecast.md")
    media_type = overrides.pop("media_type", "text/markdown")
    content = overrides.pop(
        "content",
        b"# Forecast\nThe aurora reserve target is forty-two units for Q4.",
    )
    department = overrides.pop("department", "finance")
    sensitivity = overrides.pop("sensitivity", "internal")
    assert not overrides
    return client.post(
        "/documents/upload",
        files={"file": (filename, content, media_type)},
        data={"department": department, "sensitivity": sensitivity},
        auth=auth,
    )


def test_upload_policy_and_upload_require_authentication(upload_api):
    client, _, _ = upload_api

    assert client.get("/documents/upload-policy").status_code == 401
    assert _upload(client, auth=None).status_code == 401

    policy = client.get(
        "/documents/upload-policy", auth=("Emma", "password")
    )
    assert policy.status_code == 200
    assert policy.json() == {
        "allowed_departments": ["general"],
        "allowed_sensitivities": ["internal"],
        "supported_extensions": [".markdown", ".md", ".pdf"],
        "max_upload_bytes": 128,
    }


def test_markdown_upload_list_detail_reindex_and_delete_lifecycle(upload_api):
    client, registry, indexer = upload_api

    created = _upload(client)
    assert created.status_code == 201
    body = created.json()
    document_id = body["document_id"]
    assert body["status"] == "ready"
    assert body["chunk_count"] > 0

    finance_list = client.get("/documents", auth=("Sam", "financepass"))
    employee_list = client.get("/documents", auth=("Emma", "password"))
    detail = client.get(
        f"/documents/{document_id}", auth=("Sam", "financepass")
    )
    hidden = client.get(
        f"/documents/{document_id}", auth=("Emma", "password")
    )

    assert [item["document_id"] for item in finance_list.json()] == [document_id]
    assert employee_list.json() == []
    assert detail.status_code == 200
    assert detail.json()["source_kind"] == "uploaded"
    assert "aurora reserve" in detail.json()["content"]
    assert str(Path(registry.get(document_id).storage_path).parent) not in str(
        detail.json()
    )
    assert hidden.status_code == 404

    forbidden_reindex = client.post(
        f"/documents/{document_id}/reindex", auth=("Bruce", "securepass")
    )
    reindexed = client.post(
        f"/documents/{document_id}/reindex", auth=("Cathy", "cathyceo")
    )
    assert forbidden_reindex.status_code == 404
    assert reindexed.status_code == 200
    assert reindexed.json()["chunk_count"] == body["chunk_count"]

    forbidden_delete = client.delete(
        f"/documents/{document_id}", auth=("Bruce", "securepass")
    )
    deleted = client.delete(
        f"/documents/{document_id}", auth=("Sam", "financepass")
    )
    assert forbidden_delete.status_code == 404
    assert deleted.status_code == 200
    assert deleted.json()["status"] == "deleted"
    assert document_id not in indexer.documents
    assert registry.get(document_id) is None
    assert client.get(
        f"/documents/{document_id}", auth=("Sam", "financepass")
    ).status_code == 404


def test_upload_api_status_codes_are_specific_and_safe(upload_api):
    client, _, _ = upload_api

    assert _upload(client, content=b"").status_code == 400
    assert _upload(
        client,
        filename="forecast.txt",
        media_type="text/plain",
    ).status_code == 415
    assert _upload(
        client,
        filename="forecast.pdf",
        media_type="application/pdf",
        content=b"not a PDF",
    ).status_code == 415
    assert _upload(client, content=b"x" * 129).status_code == 413
    assert _upload(
        client,
        auth=("Emma", "password"),
        department="finance",
    ).status_code == 403
    assert _upload(client, sensitivity="restricted").status_code == 403


def test_duplicate_upload_returns_conflict_with_existing_stable_id(upload_api):
    client, _, _ = upload_api

    first = _upload(client)
    duplicate = _upload(client)

    assert first.status_code == 201
    assert duplicate.status_code == 409
    assert duplicate.json()["detail"]["existing_document_id"] == first.json()[
        "document_id"
    ]


def test_unknown_document_management_endpoints_return_not_found(upload_api):
    client, _, _ = upload_api

    assert client.post(
        "/documents/doc_missing/reindex", auth=("Cathy", "cathyceo")
    ).status_code == 404
    assert client.delete(
        "/documents/doc_missing", auth=("Cathy", "cathyceo")
    ).status_code == 404


def test_management_hides_existence_outside_read_scope_but_forbids_readers(
    upload_api,
):
    client, _, indexer = upload_api
    created = _upload(
        client,
        auth=("Emma", "password"),
        department="general",
    )
    assert created.status_code == 201
    document_id = created.json()["document_id"]

    # Marketing cannot read finance; a general doc is readable by engineering.
    finance_doc = _upload(client).json()["document_id"]
    out_of_scope = client.delete(
        f"/documents/{finance_doc}", auth=("Bruce", "securepass")
    )
    missing = client.delete("/documents/doc_missing", auth=("Bruce", "securepass"))
    assert out_of_scope.status_code == missing.status_code == 404
    assert out_of_scope.json() == missing.json()

    # Tony can read the general document, so 404 would be a lie: he gets 403.
    assert client.post(
        f"/documents/{document_id}/reindex", auth=("Tony", "password123")
    ).status_code == 403
    assert client.delete(
        f"/documents/{document_id}", auth=("Tony", "password123")
    ).status_code == 403
    assert document_id in indexer.documents


def test_upload_ingestion_runs_off_the_event_loop(upload_api, monkeypatch):
    """Blocking extraction/embedding must not run on the server's event loop."""
    import asyncio

    client, _, _ = upload_api
    lifecycle = main_module.document_lifecycle_service
    original_upload = lifecycle.upload
    observed: dict[str, bool] = {}

    def recording_upload(**kwargs):
        try:
            asyncio.get_running_loop()
            observed["on_event_loop"] = True
        except RuntimeError:
            observed["on_event_loop"] = False
        return original_upload(**kwargs)

    monkeypatch.setattr(lifecycle, "upload", recording_upload)

    assert _upload(client).status_code == 201
    assert observed == {"on_event_loop": False}

from __future__ import annotations

from pathlib import Path

import pytest

from app.services.registry import DocumentRegistry
from app.services.uploads import (
    DocumentIngestionError,
    DocumentLifecycleService,
    DocumentManagementError,
    DocumentNotFoundError,
    DuplicateUploadError,
    UploadPermissionError,
    UploadTooLargeError,
)
from app.services.extraction import DocumentValidationError
from evals.harness import build_harness


pytestmark = pytest.mark.unit


class MemoryDocumentIndexer:
    def __init__(self):
        self.documents: dict[str, list[dict]] = {}
        self.fail_indexing = False
        self.delete_calls: list[str] = []

    def index_document(self, metadata: dict, chunks: list[dict]) -> int:
        document_id = metadata["document_id"]
        if self.fail_indexing:
            self.documents[document_id] = [{"text": "partial write"}]
            raise RuntimeError("private backend detail")
        self.documents[document_id] = [
            {**metadata, **chunk, "status": "ready"} for chunk in chunks
        ]
        return len(chunks)

    def delete_document(self, document_id: str) -> None:
        self.delete_calls.append(document_id)
        self.documents.pop(document_id, None)


@pytest.fixture
def lifecycle(tmp_path):
    registry = DocumentRegistry(tmp_path / "registry.sqlite3")
    indexer = MemoryDocumentIndexer()
    service = DocumentLifecycleService(
        registry,
        indexer,
        tmp_path / "uploads",
        max_upload_bytes=4096,
        chunk_size=8,
        chunk_overlap=2,
    )
    return service, registry, indexer


def _upload(
    service: DocumentLifecycleService,
    *,
    filename: str = "runbook.md",
    content: bytes | None = None,
    department: str = "engineering",
    user: dict | None = None,
):
    return service.upload(
        user=user or {"username": "Tony", "role": "engineering"},
        filename=filename,
        media_type="text/markdown",
        content=content
        if content is not None
        else (
            b"# Deployment\nThe zephyr release uses the cobalt verification "
            b"sequence before production rollout and rollback."
        ),
        department=department,
        sensitivity="internal",
    )


def test_upload_reaches_ready_with_safe_storage_and_complete_rbac_payload(lifecycle):
    service, registry, indexer = lifecycle

    record = _upload(service, filename="../../private/runbook.md")

    assert record.status == "ready"
    assert record.original_filename == "runbook.md"
    assert record.chunk_count == len(indexer.documents[record.id]) > 0
    assert Path(record.storage_path).is_relative_to(service.upload_dir.resolve())
    assert Path(record.storage_path).name == "original.md"
    assert Path(record.storage_path).read_bytes().startswith(b"# Deployment")
    assert registry.get(record.id) == record
    assert {point["chunk_index"] for point in indexer.documents[record.id]} == set(
        range(record.chunk_count)
    )
    for point in indexer.documents[record.id]:
        assert point["document_id"] == record.id
        assert point["department"] == "engineering"
        assert point["sensitivity"] == "internal"
        assert point["source_kind"] == "uploaded"
        assert point["status"] == "ready"
        assert point["section"] == "Deployment"
        assert point["path"].startswith(f"uploads/{record.id}/")
        assert str(service.upload_dir.resolve()) not in point["path"]


def test_duplicate_is_rejected_in_same_scope_but_allowed_in_another_scope(lifecycle):
    service, _, _ = lifecycle
    content = b"# Policy\nA globally useful and deterministic policy statement."
    first = _upload(service, content=content)

    with pytest.raises(DuplicateUploadError) as duplicate:
        _upload(service, content=content)

    general = _upload(service, content=content, department="general")
    assert duplicate.value.existing_document_id == first.id
    assert general.id != first.id


@pytest.mark.parametrize(
    ("filename", "media_type", "content", "error"),
    [
        ("empty.md", "text/markdown", b"", DocumentValidationError),
        ("notes.txt", "text/plain", b"content", DocumentValidationError),
        ("fake.pdf", "application/pdf", b"not-pdf", DocumentValidationError),
        ("large.md", "text/markdown", b"x" * 4097, UploadTooLargeError),
    ],
)
def test_upload_validation_rejects_empty_unsupported_mismatched_and_large_files(
    lifecycle, filename, media_type, content, error
):
    service, registry, _ = lifecycle

    with pytest.raises(error):
        service.upload(
            user={"username": "Emma", "role": "employee"},
            filename=filename,
            media_type=media_type,
            content=content,
            department="general",
            sensitivity="internal",
        )

    assert registry.list_for_departments(["general"]) == []


def test_upload_policy_blocks_cross_department_and_sensitivity_manipulation(lifecycle):
    service, registry, _ = lifecycle

    with pytest.raises(UploadPermissionError):
        _upload(
            service,
            department="finance",
            user={"username": "Emma", "role": "employee"},
        )
    with pytest.raises(UploadPermissionError):
        service.upload(
            user={"username": "Tony", "role": "engineering"},
            filename="runbook.md",
            media_type="text/markdown",
            content=b"# Runbook\nSafe content",
            department="engineering",
            sensitivity="restricted",
        )
    with pytest.raises(UploadPermissionError):
        service.upload(
            user={"username": "Mallory", "role": "guest"},
            filename="public.md",
            media_type="text/markdown",
            content=b"# Public\nUnknown roles still fail closed.",
            department="general",
            sensitivity="internal",
        )

    assert registry.list_for_departments(["finance", "engineering"]) == []


def test_backend_failure_sets_failed_status_and_removes_partial_vectors(lifecycle):
    service, registry, indexer = lifecycle
    indexer.fail_indexing = True

    with pytest.raises(DocumentIngestionError) as failure:
        _upload(service)

    record = registry.get(failure.value.document_id)
    assert failure.value.backend is True
    assert failure.value.safe_message == "Indexing service unavailable"
    assert record.status == "failed"
    assert record.chunk_count == 0
    assert record.error_message == "Indexing service unavailable"
    assert record.id not in indexer.documents
    assert record.id in indexer.delete_calls


def test_reindex_is_idempotent_and_management_is_owner_or_clevel(lifecycle):
    service, registry, indexer = lifecycle
    record = _upload(service)
    original_chunks = list(indexer.documents[record.id])

    # Outside the read scope: indistinguishable from a missing document.
    with pytest.raises(DocumentNotFoundError):
        service.reindex(record.id, {"username": "Bruce", "role": "marketing"})
    # Inside the read scope but not the owner: an explicit permission error.
    with pytest.raises(DocumentManagementError):
        service.reindex(record.id, {"username": "Peter", "role": "engineering"})

    reindexed = service.reindex(
        record.id, {"username": "Cathy", "role": "clevel"}
    )
    assert reindexed.chunk_count == record.chunk_count
    assert indexer.documents[record.id] == original_chunks
    assert registry.get(record.id).status == "ready"


def test_delete_removes_vectors_and_file_then_tombstones_registry(lifecycle):
    service, registry, indexer = lifecycle
    record = _upload(service)
    storage_path = Path(record.storage_path)

    deleted = service.delete(
        record.id, {"username": "Tony", "role": "engineering"}
    )

    assert deleted.status == "deleted"
    assert deleted.chunk_count == 0
    assert not storage_path.exists()
    assert record.id not in indexer.documents
    assert registry.get(record.id) is None
    assert registry.get(record.id, include_deleted=True) == deleted

    post_delete = build_harness(
        documents=[
            point
            for chunks in indexer.documents.values()
            for point in chunks
        ]
    )
    answer, citations, trace = post_delete.service.generate_with_trace(
        "What is the zephyr cobalt verification sequence?", "engineering"
    )
    assert trace.decision == "denied"
    assert citations == []
    assert post_delete.llm.calls == []
    assert "current access" in answer


def test_uploaded_chunks_flow_through_normal_rag_with_citation_metadata(lifecycle):
    service, _, indexer = lifecycle
    record = _upload(service)
    documents = indexer.documents[record.id]

    authorized = build_harness(documents=documents)
    answer, citations, trace = authorized.service.generate_with_trace(
        "What cobalt verification sequence is used for the zephyr release?",
        "engineering",
    )
    denied = build_harness(documents=documents)
    denied_answer, denied_citations, denied_trace = denied.service.generate_with_trace(
        "What cobalt verification sequence is used for the zephyr release?",
        "employee",
    )

    assert "cobalt verification" in answer.lower()
    assert trace.decision == "answered"
    assert len(citations) == 1
    assert citations[0].document_id == record.id
    assert citations[0].section == "Deployment"
    assert citations[0].source_kind == "uploaded"
    assert citations[0].media_type == "text/markdown"
    assert denied_trace.decision == "denied"
    assert denied_citations == []
    assert denied.llm.calls == []
    assert "current access" in denied_answer


def test_pdf_upload_and_retrieval_preserve_page_aware_citation(lifecycle):
    pymupdf = pytest.importorskip("pymupdf")
    service, registry, indexer = lifecycle
    pdf = pymupdf.open()
    first = pdf.new_page()
    first.insert_text((72, 72), "Routine launch checklist uses amber status.")
    second = pdf.new_page()
    second.insert_text((72, 72), "Orion contingency code uses violet protocol.")
    content = pdf.tobytes()
    pdf.close()

    record = service.upload(
        user={"username": "Tony", "role": "engineering"},
        filename="launch.pdf",
        media_type="application/pdf",
        content=content,
        department="engineering",
        sensitivity="internal",
    )
    pages = [point["page"] for point in indexer.documents[record.id]]
    harness = build_harness(documents=indexer.documents[record.id])
    answer, citations, trace = harness.service.generate_with_trace(
        "What protocol uses the Orion contingency code?", "engineering"
    )

    assert registry.get(record.id).status == "ready"
    assert pages == [1, 2]
    assert trace.decision == "answered"
    assert "violet protocol" in answer.lower()
    assert len(citations) == 1
    assert citations[0].page == 2
    assert citations[0].section == "Page 2"
    assert citations[0].media_type == "application/pdf"

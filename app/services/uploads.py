from __future__ import annotations

import hashlib
import os
import re
import uuid
from pathlib import Path
from typing import Mapping

from app.policy import can_manage_document, can_read_document, can_upload_document
from app.services.extraction import (
    DocumentExtractionError,
    DocumentValidationError,
    extract_document,
    validate_upload_type,
)
from app.services.indexer import IndexerService, indexer_service
from app.services.registry import (
    DocumentRecord,
    DocumentRegistry,
    DuplicateDocumentError,
)
from app.utils.chunk import chunk_segments


class UploadTooLargeError(ValueError):
    pass


class UploadPermissionError(PermissionError):
    pass


class DocumentManagementError(PermissionError):
    pass


class DocumentNotFoundError(LookupError):
    pass


class DuplicateUploadError(RuntimeError):
    def __init__(self, existing_document_id: str):
        self.existing_document_id = existing_document_id
        super().__init__("An identical document already exists in this scope")


class DocumentIngestionError(RuntimeError):
    def __init__(self, document_id: str, safe_message: str, *, backend: bool = False):
        self.document_id = document_id
        self.safe_message = safe_message
        self.backend = backend
        super().__init__(safe_message)


def sanitize_filename(filename: str) -> str:
    basename = Path((filename or "").replace("\\", "/")).name
    basename = re.sub(r"[^A-Za-z0-9._-]+", "_", basename).strip("._")
    if not basename:
        raise DocumentValidationError("Filename is invalid")
    suffix = Path(basename).suffix.lower()
    stem = Path(basename).stem[:100].strip("._") or "document"
    return f"{stem}{suffix}"


class DocumentLifecycleService:
    """Coordinates upload validation, persistence, extraction, and vector lifecycle."""

    def __init__(
        self,
        registry: DocumentRegistry,
        indexer: IndexerService,
        upload_dir: Path | str,
        *,
        max_upload_bytes: int | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ):
        self.registry = registry
        self.indexer = indexer
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.max_upload_bytes = max_upload_bytes or int(
            os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))
        )
        self.chunk_size = chunk_size or int(os.getenv("UPLOAD_CHUNK_SIZE", "800"))
        self.chunk_overlap = (
            chunk_overlap
            if chunk_overlap is not None
            else int(os.getenv("UPLOAD_CHUNK_OVERLAP", "150"))
        )

    def _document_directory(self, document_id: str) -> Path:
        root = self.upload_dir.resolve()
        directory = (root / document_id).resolve()
        if not directory.is_relative_to(root):  # pragma: no cover - generated ID invariant
            raise RuntimeError("Generated document path escaped upload directory")
        return directory

    def _storage_path(self, document_id: str, suffix: str) -> Path:
        return self._document_directory(document_id) / f"original{suffix}"

    def _chunks(self, extracted) -> list[dict]:
        chunks = chunk_segments(
            extracted.segments,
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap,
        )
        if not chunks:
            raise DocumentExtractionError("Document contains no indexable text")
        return chunks

    @staticmethod
    def _vector_metadata(record: DocumentRecord, title: str) -> dict:
        return {
            "document_id": record.id,
            "path": f"uploads/{record.id}/{record.original_filename}",
            "department": record.department,
            "sensitivity": record.sensitivity,
            "tenant_id": "default",
            "title": title,
            "original_filename": record.original_filename,
            "media_type": record.media_type,
            "uploaded_by": record.uploaded_by,
            "uploaded_at": record.uploaded_at,
            "content_hash": record.content_hash,
            "version": f"v{record.version}",
            "source_kind": "uploaded",
            "status": "ready",
        }

    def _ingest_record(self, record: DocumentRecord, content: bytes) -> DocumentRecord:
        self.registry.update_status(
            record.id, "processing", chunk_count=0, error_message=None
        )
        try:
            extracted = extract_document(
                content, record.original_filename, record.media_type
            )
            chunks = self._chunks(extracted)
            count = self.indexer.index_document(
                self._vector_metadata(record, extracted.title), chunks
            )
            return self.registry.update_status(
                record.id,
                "ready",
                chunk_count=count,
                error_message=None,
                preview=extracted.preview,
                title=extracted.title,
            )
        except (DocumentValidationError, DocumentExtractionError) as exc:
            try:
                self.indexer.delete_document(record.id)
            except Exception:
                pass
            self.registry.update_status(
                record.id,
                "failed",
                chunk_count=0,
                error_message=str(exc),
            )
            raise DocumentIngestionError(record.id, str(exc)) from exc
        except Exception as exc:
            try:
                self.indexer.delete_document(record.id)
            except Exception:
                pass
            self.registry.update_status(
                record.id,
                "failed",
                chunk_count=0,
                error_message="Indexing service unavailable",
            )
            raise DocumentIngestionError(
                record.id, "Indexing service unavailable", backend=True
            ) from exc

    def upload(
        self,
        *,
        user: Mapping[str, str],
        filename: str,
        media_type: str,
        content: bytes,
        department: str,
        sensitivity: str,
    ) -> DocumentRecord:
        safe_filename = sanitize_filename(filename)
        if not content:
            raise DocumentValidationError("Document is empty")
        if len(content) > self.max_upload_bytes:
            raise UploadTooLargeError(
                f"Document exceeds the {self.max_upload_bytes}-byte upload limit"
            )
        suffix = validate_upload_type(safe_filename, media_type, content)
        if not can_upload_document(user, department, sensitivity):
            raise UploadPermissionError("Role cannot upload to the requested scope")

        content_hash = hashlib.sha256(content).hexdigest()
        duplicate = self.registry.find_duplicate(
            department, sensitivity, content_hash
        )
        if duplicate:
            raise DuplicateUploadError(duplicate.id)

        document_id = f"doc_{uuid.uuid4().hex}"
        storage_path = self._storage_path(document_id, suffix)
        stored_filename = storage_path.name
        title = Path(safe_filename).stem.replace("_", " ").title()
        try:
            record = self.registry.create(
                document_id=document_id,
                original_filename=safe_filename,
                stored_filename=stored_filename,
                media_type=media_type.split(";", 1)[0].lower(),
                department=department,
                sensitivity=sensitivity,
                uploaded_by=user["username"],
                content_hash=content_hash,
                storage_path=str(storage_path),
                title=title,
            )
        except DuplicateDocumentError as exc:
            duplicate = self.registry.find_duplicate(
                department, sensitivity, content_hash
            )
            raise DuplicateUploadError(duplicate.id if duplicate else "existing") from exc

        try:
            storage_path.parent.mkdir(parents=True, exist_ok=False)
            storage_path.write_bytes(content)
        except Exception as exc:
            self.registry.update_status(
                record.id,
                "failed",
                error_message="Document storage unavailable",
            )
            raise DocumentIngestionError(
                record.id, "Document storage unavailable", backend=True
            ) from exc
        return self._ingest_record(record, content)

    def _manageable_record(
        self, document_id: str, user: Mapping[str, str]
    ) -> DocumentRecord:
        record = self.registry.get(document_id)
        if record is None:
            raise DocumentNotFoundError(document_id)
        # Callers outside the document's read scope get the same answer as for
        # a missing ID, so management endpoints cannot confirm that restricted
        # documents exist. Only readers who are not managers see "forbidden".
        if not can_read_document(
            user.get("role", ""), record.department, record.sensitivity
        ):
            raise DocumentNotFoundError(document_id)
        if not can_manage_document(user, record.uploaded_by):
            raise DocumentManagementError("Document management is not permitted")
        return record

    def reindex(
        self, document_id: str, user: Mapping[str, str]
    ) -> DocumentRecord:
        record = self._manageable_record(document_id, user)
        storage_path = Path(record.storage_path).resolve()
        if (
            not storage_path.is_relative_to(self.upload_dir.resolve())
            or not storage_path.is_file()
        ):
            self.registry.update_status(
                record.id,
                "failed",
                chunk_count=0,
                error_message="Stored document is unavailable",
            )
            raise DocumentIngestionError(record.id, "Stored document is unavailable")
        return self._ingest_record(record, storage_path.read_bytes())

    def delete(self, document_id: str, user: Mapping[str, str]) -> DocumentRecord:
        record = self._manageable_record(document_id, user)
        self.indexer.delete_document(record.id)
        deleted = self.registry.mark_deleted(record.id)
        storage_path = Path(record.storage_path).resolve()
        if storage_path.is_relative_to(self.upload_dir.resolve()):
            try:
                storage_path.unlink(missing_ok=True)
                storage_path.parent.rmdir()
            except OSError:
                # The tombstone and vector deletion are the security boundary;
                # filesystem cleanup can be retried operationally.
                pass
        return deleted


UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "data/uploads/files"))
REGISTRY_PATH = Path(
    os.getenv("DOCUMENT_REGISTRY_PATH", str(UPLOAD_DIR.parent / "registry.sqlite3"))
)
document_registry = DocumentRegistry(REGISTRY_PATH)
document_lifecycle_service = DocumentLifecycleService(
    document_registry, indexer_service, UPLOAD_DIR
)


__all__ = [
    "DocumentIngestionError",
    "DocumentLifecycleService",
    "DocumentManagementError",
    "DocumentNotFoundError",
    "DuplicateUploadError",
    "UploadPermissionError",
    "UploadTooLargeError",
    "document_lifecycle_service",
    "document_registry",
    "sanitize_filename",
]

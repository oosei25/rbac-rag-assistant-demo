from __future__ import annotations

import uuid
from pathlib import Path
from typing import Callable, Iterator

from app.policy import allowed_departments, allowed_sensitivities
from app.schemas import DocumentDetail, DocumentSummary
from app.services.extraction import DocumentExtractionError, extract_document
from app.services.registry import DocumentRecord, DocumentRegistry
from app.utils.io import read_file


SUPPORTED_SUFFIXES = {".csv", ".md", ".txt"}


def safe_document_path(path: Path, data_dir: Path) -> str:
    """Return a stable path relative to DATA_DIR, never a host path."""
    root = data_dir.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("Document is outside DATA_DIR")
    return resolved.relative_to(root).as_posix()


def canonical_document_id(path: Path, data_dir: Path) -> str:
    safe_path = safe_document_path(path, data_dir)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"rbac-rag:{safe_path}"))


def department_from_path(path: Path, data_dir: Path) -> str:
    parts = Path(safe_document_path(path, data_dir)).parts
    return parts[0] if len(parts) > 1 else "general"


def document_title(path: Path, content: str) -> str:
    if path.suffix.lower() == ".md":
        for line in content.splitlines():
            if line.lstrip().startswith("#"):
                title = line.lstrip("# ").strip()
                if title:
                    return title
    return path.stem.replace("_", " ").strip().title()


def document_preview(content: str, limit: int = 400) -> str:
    lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    preview = " ".join(lines[:3])
    return preview[:limit] + ("…" if len(preview) > limit else "")


class DocumentService:
    """Reads only documents authorized for the authenticated role."""

    def __init__(
        self,
        data_dir: Path | str,
        registry: DocumentRegistry | None = None,
        upload_dir: Path | str | None = None,
        chunk_counter: Callable[[str], int] | None = None,
    ):
        self.data_dir = Path(data_dir)
        self.registry = registry
        self.upload_dir = Path(upload_dir) if upload_dir is not None else None
        self.chunk_counter = chunk_counter

    def _bundled_chunk_count(self, document_id: str) -> int | None:
        """Report indexed chunks for a bundled file, or None when unknown.

        Bundled files have no registry row, so the vector store is the only
        record of what was indexed. Listing must not fail if it is unreachable.
        """
        if self.chunk_counter is None:
            return None
        try:
            return max(0, int(self.chunk_counter(document_id)))
        except Exception:
            return None

    def _paths(self) -> Iterator[Path]:
        if not self.data_dir.exists():
            return
        for path in sorted(self.data_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
                try:
                    safe_document_path(path, self.data_dir)
                except ValueError:
                    continue
                yield path

    def list_for_role(self, role: str) -> list[DocumentSummary]:
        allowed = set(allowed_departments(role))
        if not allowed:
            return []

        documents: list[DocumentSummary] = []
        for path in self._paths():
            department = department_from_path(path, self.data_dir)
            if department not in allowed:
                continue
            content = read_file(path)
            if not content:
                continue
            document_id = canonical_document_id(path, self.data_dir)
            documents.append(
                DocumentSummary(
                    document_id=document_id,
                    path=safe_document_path(path, self.data_dir),
                    title=document_title(path, content),
                    department=department,
                    preview=document_preview(content),
                    original_filename=path.name,
                    media_type=(
                        "text/markdown" if path.suffix.lower() == ".md" else "text/plain"
                    ),
                    sensitivity="internal",
                    uploaded_by="bundled",
                    status="ready",
                    chunk_count=self._bundled_chunk_count(document_id),
                    source_kind="bundled",
                )
            )
        if self.registry is not None:
            allowed_sensitivity = allowed_sensitivities(role)
            for record in self.registry.list_for_departments(allowed):
                if record.sensitivity not in allowed_sensitivity:
                    continue
                documents.append(self._uploaded_summary(record))
        return documents

    @staticmethod
    def _public_upload_path(record: DocumentRecord) -> str:
        return f"uploads/{record.id}/{record.original_filename}"

    def _uploaded_summary(self, record: DocumentRecord) -> DocumentSummary:
        return DocumentSummary(
            document_id=record.id,
            path=self._public_upload_path(record),
            title=record.title,
            department=record.department,
            preview=record.preview,
            original_filename=record.original_filename,
            media_type=record.media_type,
            sensitivity=record.sensitivity,
            uploaded_by=record.uploaded_by,
            uploaded_at=record.uploaded_at,
            updated_at=record.updated_at,
            status=record.status,
            chunk_count=record.chunk_count,
            version=record.version,
            source_kind="uploaded",
            error_message=record.error_message,
        )

    def get_for_role(self, document_id: str, role: str) -> DocumentDetail | None:
        allowed = set(allowed_departments(role))
        if not allowed:
            return None

        for path in self._paths():
            department = department_from_path(path, self.data_dir)
            if department not in allowed:
                continue
            if canonical_document_id(path, self.data_dir) != document_id:
                continue
            content = read_file(path)
            if not content:
                return None
            return DocumentDetail(
                document_id=document_id,
                path=safe_document_path(path, self.data_dir),
                title=document_title(path, content),
                department=department,
                preview=document_preview(content),
                original_filename=path.name,
                media_type=(
                    "text/markdown" if path.suffix.lower() == ".md" else "text/plain"
                ),
                sensitivity="internal",
                uploaded_by="bundled",
                status="ready",
                chunk_count=self._bundled_chunk_count(document_id),
                source_kind="bundled",
                content=content,
            )
        if self.registry is None:
            return None
        record = self.registry.get(document_id)
        if (
            record is None
            or record.department not in allowed
            or record.sensitivity not in allowed_sensitivities(role)
        ):
            return None
        summary = self._uploaded_summary(record)
        content = ""
        if record.status == "ready" and self.upload_dir is not None:
            storage_path = Path(record.storage_path).resolve()
            if (
                storage_path.is_relative_to(self.upload_dir.resolve())
                and storage_path.is_file()
            ):
                try:
                    extracted = extract_document(
                        storage_path.read_bytes(),
                        record.original_filename,
                        record.media_type,
                    )
                    content = "\n\n".join(
                        (
                            f"Page {segment['page']}\n{segment['text']}"
                            if segment.get("page")
                            else (
                                f"## {segment['section']}\n{segment['text']}"
                                if segment.get("section")
                                else segment["text"]
                            )
                        )
                        for segment in extracted.segments
                    )
                except DocumentExtractionError:
                    content = "Preview unavailable."
        elif record.status == "failed":
            content = "Document ingestion failed; no content is available for retrieval."
        return DocumentDetail(**summary.model_dump(), content=content)

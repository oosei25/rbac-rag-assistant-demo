from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


SUPPORTED_UPLOAD_TYPES = {
    ".pdf": {"application/pdf"},
    ".md": {"text/markdown", "text/plain"},
    ".markdown": {"text/markdown", "text/plain"},
}


class DocumentValidationError(ValueError):
    pass


class UnsupportedDocumentTypeError(DocumentValidationError):
    """The declared filename/media type does not match a supported document."""


class DocumentExtractionError(ValueError):
    pass


@dataclass(frozen=True)
class ExtractedDocument:
    title: str
    segments: list[dict]
    preview: str


def validate_upload_type(filename: str, media_type: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_UPLOAD_TYPES:
        raise UnsupportedDocumentTypeError("Only PDF and Markdown files are supported")
    normalized_media_type = (media_type or "").split(";", 1)[0].strip().lower()
    if normalized_media_type not in SUPPORTED_UPLOAD_TYPES[suffix]:
        raise UnsupportedDocumentTypeError(
            "File extension and content type do not match"
        )
    if suffix == ".pdf" and not content.startswith(b"%PDF-"):
        raise UnsupportedDocumentTypeError("File content is not a valid PDF")
    if suffix != ".pdf" and content.startswith(b"%PDF-"):
        raise UnsupportedDocumentTypeError("PDF content must use a .pdf filename")
    return suffix


def _preview(segments: list[dict], limit: int = 400) -> str:
    combined = " ".join(segment["text"] for segment in segments if segment["text"])
    return combined[:limit] + ("…" if len(combined) > limit else "")


def _normalize_markdown(text: str) -> str:
    text = re.sub(r"!\[([^]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"^\s*```[^\n]*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"[`*_~]", "", text)
    text = re.sub(r"(?m)^\s*(?:[-+]|\d+[.)])\s+", "", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def extract_markdown(content: bytes, filename: str) -> ExtractedDocument:
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentExtractionError("Markdown must be valid UTF-8 text") from exc
    if not text.strip():
        raise DocumentExtractionError("Document contains no readable text")

    headings: list[str] = []
    segments: list[dict] = []
    buffer: list[str] = []

    def flush() -> None:
        normalized = _normalize_markdown("\n".join(buffer))
        if normalized:
            segments.append(
                {
                    "text": normalized,
                    "section": " > ".join(headings) if headings else "Document",
                    "page": None,
                }
            )
        buffer.clear()

    for line in text.splitlines():
        heading = re.match(r"^\s*(#{1,6})\s+(.+?)\s*$", line)
        if not heading:
            buffer.append(line)
            continue
        flush()
        level = len(heading.group(1))
        label = _normalize_markdown(heading.group(2))
        headings[:] = headings[: level - 1]
        headings.append(label)
    flush()
    if not segments:
        raise DocumentExtractionError("Document contains no readable text")
    title = headings[0] if headings else Path(filename).stem.replace("_", " ").title()
    first_heading = re.search(r"^\s*#\s+(.+?)\s*$", text, flags=re.MULTILINE)
    if first_heading:
        title = _normalize_markdown(first_heading.group(1))
    return ExtractedDocument(title=title, segments=segments, preview=_preview(segments))


def extract_pdf(content: bytes, filename: str) -> ExtractedDocument:
    try:
        import pymupdf

        document = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise DocumentExtractionError("PDF is unreadable or corrupt") from exc

    segments: list[dict] = []
    try:
        if document.needs_pass:
            raise DocumentExtractionError("Password-protected PDFs are not supported")
        for page_number, page in enumerate(document, 1):
            text = "\n".join(
                line.strip() for line in page.get_text("text", sort=True).splitlines()
            ).strip()
            if text:
                segments.append(
                    {"text": text, "page": page_number, "section": None}
                )
        metadata = document.metadata or {}
    except DocumentExtractionError:
        raise
    except Exception as exc:
        raise DocumentExtractionError("PDF text extraction failed") from exc
    finally:
        document.close()
    if not segments:
        raise DocumentExtractionError(
            "PDF contains no extractable text; scanned PDFs require OCR"
        )
    title = (metadata.get("title") or "").strip()
    if not title:
        title = Path(filename).stem.replace("_", " ").title()
    return ExtractedDocument(title=title, segments=segments, preview=_preview(segments))


def extract_document(
    content: bytes, filename: str, media_type: str
) -> ExtractedDocument:
    suffix = validate_upload_type(filename, media_type, content)
    if suffix == ".pdf":
        return extract_pdf(content, filename)
    return extract_markdown(content, filename)


__all__ = [
    "DocumentExtractionError",
    "DocumentValidationError",
    "ExtractedDocument",
    "SUPPORTED_UPLOAD_TYPES",
    "UnsupportedDocumentTypeError",
    "extract_document",
    "extract_markdown",
    "extract_pdf",
    "validate_upload_type",
]

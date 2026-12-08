from __future__ import annotations

import pytest

from app.services.extraction import (
    DocumentExtractionError,
    UnsupportedDocumentTypeError,
    extract_markdown,
    extract_pdf,
    validate_upload_type,
)


pytestmark = pytest.mark.unit


def test_markdown_extraction_preserves_heading_hierarchy_and_normalizes_markup():
    extracted = extract_markdown(
        b"# Operations\nIntro with [a link](https://example.test).\n"
        b"## On call\n**Escalate** through the roster.\n"
        b"### Weekend\nUse the backup rota.",
        "operations.md",
    )

    assert extracted.title == "Operations"
    assert [segment["section"] for segment in extracted.segments] == [
        "Operations",
        "Operations > On call",
        "Operations > On call > Weekend",
    ]
    assert extracted.segments[0]["text"] == "Intro with a link."
    assert extracted.segments[1]["text"] == "Escalate through the roster."
    assert "backup rota" in extracted.preview


@pytest.mark.parametrize(
    ("filename", "media_type", "content"),
    [
        ("notes.txt", "text/plain", b"text"),
        ("notes.md", "application/pdf", b"text"),
        ("notes.pdf", "application/pdf", b"not a PDF"),
        ("notes.md", "text/markdown", b"%PDF-fake"),
    ],
)
def test_upload_type_validation_rejects_extension_mime_and_magic_mismatches(
    filename, media_type, content
):
    with pytest.raises(UnsupportedDocumentTypeError):
        validate_upload_type(filename, media_type, content)


def test_pdf_extraction_preserves_one_based_page_numbers():
    pymupdf = pytest.importorskip("pymupdf")
    document = pymupdf.open()
    first = document.new_page()
    first.insert_text((72, 72), "Alpha launch instructions")
    second = document.new_page()
    second.insert_text((72, 72), "Beta rollback instructions")
    content = document.tobytes()
    document.close()

    extracted = extract_pdf(content, "runbook.pdf")

    assert [segment["page"] for segment in extracted.segments] == [1, 2]
    assert "Alpha launch" in extracted.segments[0]["text"]
    assert "Beta rollback" in extracted.segments[1]["text"]


def test_pdf_extraction_reports_ocr_limitation_for_image_only_document():
    pymupdf = pytest.importorskip("pymupdf")
    document = pymupdf.open()
    document.new_page()
    content = document.tobytes()
    document.close()

    with pytest.raises(DocumentExtractionError, match="require OCR"):
        extract_pdf(content, "scan.pdf")


def test_pdf_extraction_rejects_corrupt_input():
    pytest.importorskip("pymupdf")

    with pytest.raises(DocumentExtractionError, match="unreadable or corrupt"):
        extract_pdf(b"%PDF-corrupt", "broken.pdf")

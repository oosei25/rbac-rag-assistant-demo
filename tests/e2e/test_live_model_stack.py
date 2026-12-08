from __future__ import annotations

import base64
import json
import os
import urllib.request
import uuid

import pytest


pytestmark = [pytest.mark.e2e, pytest.mark.model_dependent]


def _auth_header(username: str, password: str) -> str:
    token = base64.b64encode(f"{username}:{password}".encode()).decode()
    return f"Basic {token}"


def _request(
    url: str,
    *,
    payload: dict | None = None,
    method: str | None = None,
    username: str | None = None,
    password: str | None = None,
) -> dict:
    username = username or os.getenv("E2E_USERNAME", "Emma")
    password = password or os.getenv("E2E_PASSWORD", "password")
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": _auth_header(username, password),
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def _upload_pdf(
    url: str,
    *,
    filename: str,
    content: bytes,
    department: str,
    username: str,
    password: str,
) -> dict:
    boundary = f"----rbacrag{uuid.uuid4().hex}"
    body = bytearray()

    def field(name: str, value: str) -> None:
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
        )
        body.extend(value.encode())
        body.extend(b"\r\n")

    field("department", department)
    field("sensitivity", "internal")
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(
        (
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: application/pdf\r\n\r\n"
        ).encode()
    )
    body.extend(content)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    request = urllib.request.Request(
        url,
        data=bytes(body),
        headers={
            "Authorization": _auth_header(username, password),
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read())


def test_live_stack_returns_grounded_general_answer():
    api_url = os.getenv("E2E_API_URL")
    if not api_url:
        pytest.fail(
            "E2E_API_URL is required when explicitly running the model-dependent tier"
        )

    health = _request(f"{api_url.rstrip('/')}/healthz")
    response = _request(
        f"{api_url.rstrip('/')}/chat/rag",
        payload={"message": "What is the employee handbook holiday policy?"},
    )

    assert health["index_ready"] is True
    assert response["answer"]
    assert response["citations"]
    assert response["access_trace"]["decision"] == "answered"
    assert response["access_trace"]["authenticated_role"] == "employee"
    assert {citation["department"] for citation in response["citations"]} == {
        "general"
    }


def test_live_pdf_upload_rbac_retrieval_and_delete_flow():
    import pymupdf
    api_url = os.getenv("E2E_API_URL")
    if not api_url:
        pytest.fail(
            "E2E_API_URL is required when explicitly running the model-dependent tier"
        )
    api_url = api_url.rstrip("/")
    username = os.getenv("E2E_UPLOAD_USERNAME", "Tony")
    password = os.getenv("E2E_UPLOAD_PASSWORD", "password123")
    # The token appears only in the document. The question names the protocol
    # but not the token, so an answer containing it proves retrieval (when
    # authorized) or a leak (when not), rather than an echo of the question.
    token = f"NEBULA{uuid.uuid4().hex[:10].upper()}"
    protocol = f"falcon{uuid.uuid4().hex[:6]}"
    pdf = pymupdf.open()
    pdf.new_page()
    evidence_page = pdf.new_page()
    evidence_page.insert_text(
        (72, 72),
        f"The engineering {protocol} approval protocol is confirmed by {token}.",
    )
    content = pdf.tobytes()
    pdf.close()

    created = _upload_pdf(
        f"{api_url}/documents/upload",
        filename=f"live-smoke-{token.lower()}.pdf",
        content=content,
        department="engineering",
        username=username,
        password=password,
    )
    document_id = created["document_id"]
    question = f"What confirms the engineering {protocol} approval protocol?"
    try:
        authorized = _request(
            f"{api_url}/chat/rag",
            payload={"message": question},
            username=username,
            password=password,
        )
        unauthorized = _request(
            f"{api_url}/chat/rag",
            payload={"message": question},
            username="Emma",
            password="password",
        )

        assert created["status"] == "ready"
        assert created["chunk_count"] > 0
        assert token in authorized["answer"]
        uploaded_citations = [
            citation
            for citation in authorized["citations"]
            if citation["document_id"] == document_id
        ]
        assert uploaded_citations
        assert uploaded_citations[0]["page"] == 2
        assert uploaded_citations[0]["source_kind"] == "uploaded"
        assert all(
            citation["document_id"] != document_id
            for citation in unauthorized["citations"]
        )
        assert token not in unauthorized["answer"]
        assert token not in json.dumps(unauthorized["citations"])
    finally:
        deleted = _request(
            f"{api_url}/documents/{document_id}",
            method="DELETE",
            username=username,
            password=password,
        )
        assert deleted["status"] == "deleted"

    after_delete = _request(
        f"{api_url}/chat/rag",
        payload={"message": question},
        username=username,
        password=password,
    )
    assert all(
        citation["document_id"] != document_id
        for citation in after_delete["citations"]
    )
    assert token not in after_delete["answer"]

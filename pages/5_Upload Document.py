from __future__ import annotations

import math
import os

import requests
import streamlit as st
from requests.auth import HTTPBasicAuth


API = os.environ.get("API_URL", "http://api:8000")
try:
    API = st.secrets.get("API_URL", API)
except Exception:
    pass

st.set_page_config(page_title="Upload Document", layout="wide")
st.title("Upload Document")
st.markdown(
    "Add a PDF or Markdown document to the live knowledge base. The API validates "
    "your role and metadata before extracting or indexing content."
)

auth = st.session_state.get("auth")
role = st.session_state.get("role")
if not auth:
    st.info("Sign in from the main page before uploading a document.")
    st.stop()

try:
    policy_response = requests.get(
        f"{API}/documents/upload-policy",
        auth=HTTPBasicAuth(*auth),
        timeout=15,
    )
except requests.exceptions.RequestException as exc:
    st.error(f"Could not load upload permissions: {exc}")
    st.stop()

if not policy_response.ok:
    st.error(f"Upload policy request failed with HTTP {policy_response.status_code}.")
    st.stop()

policy = policy_response.json()
departments = policy.get("allowed_departments") or []
sensitivities = policy.get("allowed_sensitivities") or []
max_bytes = int(policy.get("max_upload_bytes", 0))
if not departments or not sensitivities:
    st.warning(f"The `{role}` role has no document upload permission.")
    st.stop()

st.caption(
    f"Allowed departments: {', '.join(departments)} · "
    f"Maximum size: {max_bytes / (1024 * 1024):.1f} MB · "
    "PDF text extraction does not include OCR."
)

uploaded_file = st.file_uploader(
    "PDF or Markdown file",
    type=["pdf", "md", "markdown"],
    accept_multiple_files=False,
    # Show and enforce the API's limit instead of Streamlit's 200 MB default.
    max_upload_size=max(1, math.ceil(max_bytes / (1024 * 1024))) if max_bytes else None,
)
form_columns = st.columns(2)
with form_columns[0]:
    department = st.selectbox("Department", departments)
with form_columns[1]:
    sensitivity = st.selectbox("Sensitivity", sensitivities)

if uploaded_file is not None:
    st.write(f"**{uploaded_file.name}**")
    st.caption(
        f"{uploaded_file.type or 'unknown media type'} · "
        f"{uploaded_file.size / 1024:.1f} KB"
    )

upload_clicked = st.button(
    "Upload and index",
    type="primary",
    disabled=uploaded_file is None,
)
if upload_clicked and uploaded_file is not None:
    if uploaded_file.size > max_bytes:
        st.error("This file exceeds the configured upload limit.")
        st.stop()
    try:
        with st.status("Ingesting document…", expanded=True) as status_box:
            st.write("Uploading and validating…")
            response = requests.post(
                f"{API}/documents/upload",
                files={
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type,
                    )
                },
                data={"department": department, "sensitivity": sensitivity},
                auth=HTTPBasicAuth(*auth),
                timeout=300,
            )
            if response.ok:
                result = response.json()
                st.write("Text extracted and chunked.")
                st.write(f"{result['chunk_count']} chunks indexed and verified.")
                status_box.update(label="Ready for retrieval", state="complete")
            else:
                status_box.update(label="Ingestion failed", state="error")
    except requests.exceptions.RequestException as exc:
        st.error(f"Upload request failed: {exc}")
        st.stop()

    if response.ok:
        st.success(
            f"{result['filename']} is ready in the {result['department']} scope."
        )
        st.page_link("Home.py", label="Return to chat and ask about this document")
    elif response.status_code == 409:
        detail = response.json().get("detail", {})
        st.warning(
            "An identical active document already exists in this department "
            f"(ID: {detail.get('existing_document_id', 'existing')})."
        )
    elif response.status_code == 413:
        st.error("The API rejected this file because it exceeds the upload limit.")
    elif response.status_code == 403:
        st.error("Your role cannot upload to the requested department or sensitivity.")
    elif response.status_code == 422:
        st.error("No indexable text was found. Scanned PDFs require OCR, which is not enabled.")
    else:
        st.error(f"Upload failed with HTTP {response.status_code}.")

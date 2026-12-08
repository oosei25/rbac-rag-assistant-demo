# RBAC-RAG Assistant

[![CI](https://github.com/oosei25/rbac-rag-assistant-demo/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/oosei25/rbac-rag-assistant-demo/actions/workflows/ci.yml)

RBAC-RAG Assistant is a local-first retrieval-augmented generation application for internal knowledge bases. It combines role-based access control, document retrieval, source citations, and local LLM inference to demonstrate how an organization can expose private documents through a controlled assistant experience.

The stack uses Streamlit for the user interface, FastAPI for the backend API, Qdrant for vector search, sentence-transformers for local embeddings, LangGraph for the optional graph workflow, and Ollama for local chat completion.

**Security evaluation:** 51 of 51 deterministic cases pass, with 0 unauthorized
source or content leaks across all 30 role-and-department combinations
([report](reports/security-evals/security-evaluation.md)).

<p align="center">
  <img src="docs/screenshot-security-lab.png" alt="Security Lab asking both roles 'What are the latest financial revenue results?': Marketing answers with the Q4 marketing report's $9.5 million campaign revenue, Finance with the company's Q4 2024 revenue of $2.6 billion, each citing only its own department's report" width="750">
  <br>
  <em>One question, two roles: each answer and its sources come only from documents that role may read.</em>
</p>

## Highlights

- **Role-scoped retrieval.** The role's department filter runs inside the
  vector query and is rechecked on every result, so out-of-scope text never
  reaches the model.
- **Explainable answers.** RAG and LangGraph modes return validated citations,
  source cards with authorized excerpts, and an access-decision trace.
- **Security Lab.** C-level users can run one question under two roles and
  compare the answers side by side.
- **Live uploads.** PDF and Markdown files are authorized, extracted, chunked,
  and searchable as soon as the upload finishes.
- **Runs entirely on your machine.** Ollama, Qdrant, and local embeddings; no
  hosted model or API key is needed.

## Architecture

```mermaid
flowchart LR
  subgraph UI["User Interface"]
    Streamlit["Streamlit app"]
  end

  subgraph API["FastAPI Backend"]
    Auth["Basic auth and RBAC"]
    Rag["RAG service"]
    Graph["LangGraph workflow"]
    Lab["Security Lab comparison"]
    Indexer["Indexer service"]
    Documents["Authorized document APIs"]
    Registry[("SQLite document registry")]
    Extraction["PDF / Markdown extraction"]
  end

  subgraph Data["Knowledge Base"]
    Docs["resources/data/<department>"]
    Uploads["data/uploads/<document-id>"]
    Qdrant["Qdrant vector store"]
  end

  subgraph LLM["Local Model Runtime"]
    Ollama["Ollama - qwen2.5:3b-instruct"]
  end

  Streamlit -->|"HTTP + Basic Auth"| Auth
  Auth --> Rag
  Auth --> Graph
  Auth --> Lab
  Auth --> Documents
  Documents --> Registry
  Documents --> Uploads
  Documents --> Extraction
  Extraction --> Indexer
  Docs --> Indexer
  Docs --> Documents
  Indexer --> Qdrant
  Rag --> Qdrant
  Graph --> Qdrant
  Lab --> Rag
  Rag --> Ollama
  Graph --> Ollama
  Rag -->|"answer + structured citations"| Streamlit
  Graph -->|"answer + structured citations"| Streamlit
  Documents -->|"authorized documents only"| Streamlit
```

## Repository Layout

```text
.
|-- app/
|   |-- graph/              # LangGraph RAG workflow
|   |-- services/           # Auth, indexing, retrieval, generation helpers
|   |-- schemas/            # Pydantic models
|   |-- utils/              # File reading and chunking utilities
|   |-- main.py             # FastAPI application
|   `-- policy.py           # Role-to-department access policy
|-- docs/                   # Screenshots
|-- evals/                  # Deterministic fixtures, fakes, and report runner
|-- pages/                  # Explorer, upload, analytics, admin, and Security Lab views
|-- resources/data/         # Sample department documents
|-- scripts/                # CLI utilities
|-- tests/                  # Unit, integration, security, and explicit E2E tiers
|-- Home.py                 # Streamlit entrypoint
|-- docker-compose.yml      # Qdrant, Ollama, API, and web services (pinned image versions)
|-- pyproject.toml          # Dependency source of truth: `api` / `web` extras, `dev` group
`-- uv.lock                 # Fully pinned, cross-platform lockfile used locally, in CI, and in Docker
```

## Quick Start

### Prerequisites

- Docker Desktop
- [uv](https://docs.astral.sh/uv/) for local development. It installs Python 3.11
  (pinned in `.python-version`) automatically if needed.
- About 9 GB of free disk space: roughly 7 GB of Docker images plus the
  1.9 GB chat model

### 1. Configure Environment (Optional)

Docker Compose reads `.env` when it exists and otherwise uses built-in
defaults, so this step is only needed to change a setting:

```bash
cp .env.example .env
```

The defaults use:

- `VECTOR_DB=qdrant`
- `EMBED_BACKEND=local`
- `ST_MODEL=sentence-transformers/all-MiniLM-L6-v2`
- `OLLAMA_MODEL=qwen2.5:3b-instruct`

### 2. Start Infrastructure

```bash
docker compose up -d qdrant ollama
docker compose exec ollama ollama pull qwen2.5:3b-instruct
```

### 3. Run the Full Docker Stack

```bash
docker compose up --build api web
```

Open the application at:

- Streamlit UI: <http://localhost:8501>
- FastAPI backend: <http://localhost:8000>
- API health check: <http://localhost:8000/healthz>

Every published port binds to `127.0.0.1`, so the stack is reachable only from
this machine, not from other devices on your network. See
[Security Scope](#security-scope) for why.

### 4. Local Development Mode

For faster iteration, run Qdrant and Ollama in Docker and run the API/UI from the local virtual environment:

```bash
make install          # uv sync --locked --all-extras -> .venv
source .venv/bin/activate

docker compose up -d qdrant ollama
docker compose exec ollama ollama pull qwen2.5:3b-instruct
```

Start the API. `AUTO_INDEX=1` is the default and refreshes bundled documents before the API becomes ready while preserving uploaded-document vectors:

```bash
PYTHONPATH=. \
VECTOR_DB=qdrant \
QDRANT_URL=http://localhost:6333 \
OLLAMA_HOST=http://localhost:11434 \
DATA_DIR=resources/data \
AUTO_INDEX=1 \
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Start the UI in a second terminal:

```bash
PYTHONPATH=. \
API_URL=http://127.0.0.1:8000 \
streamlit run Home.py --server.port=8501 --server.address=127.0.0.1
```

## Demo Users

The project ships with local demo users for role-based testing:

| Username | Password | Role |
| --- | --- | --- |
| `Peter` | `pete123` | Engineering |
| `Mariam` | `mariampass123` | Marketing |
| `Natasha` | `hrpass123` | HR |
| `Sam` | `financepass` | Finance |
| `Cathy` | `cathyceo` | C-level |
| `Emma` | `password` | Employee |

These credentials are for local demonstration only. Replace them with `BASIC_USERS_JSON` or a production identity provider before using this pattern beyond a demo environment.

## Two-Minute Tour

With the stack running, open <http://localhost:8501> and pick each user from
the sidebar's quick-pick list:

1. **A refusal.** Sign in as `Peter` (Engineering) and ask
   *"Summarize the latest marketing report and cite sources."* He is told he
   lacks access, and the trace shows a request for Marketing from a role that
   may search only Engineering and General.
2. **Same question, different answers.** Sign in as `Mariam` (Marketing) and
   ask *"What are the latest financial revenue results?"* She gets only the
   campaign revenue in the Marketing report, measured in millions. Ask again as
   `Sam` (Finance) to get the company's Q4 2024 revenue of $2.6 billion, cited
   from Finance documents.
3. **Side by side.** Sign in as `Cathy` (C-level), open **Security Lab**, and
   run the *Marketing vs Finance — financial results* preset to see both
   answers and their access traces next to each other.

## Application Views

### Chat

The main chat screen supports both RAG and Graph execution modes. Each response
includes a safe access-decision trace and structured source cards showing the
citation number, title, department, section, relevance score, and expandable
authorized excerpt. Rejected document metadata is never included in the trace.

<p align="center">
  <img src="docs/screenshot-access-trace.png" alt="Access decision trace for the HR role: allowed departments general and hr, 25 chunks after the policy filter, 11 after relevance, 4 selected, followed by the authorized source cards" width="750">
</p>

### Document Explorer

The document explorer calls authenticated FastAPI endpoints. It shows bundled
and live documents with their type, sensitivity, uploader, date, lifecycle
status, and the number of chunks indexed in the vector store. The API filters
documents by role before reading or returning content; the Streamlit container
does not contain the knowledge-base files.

<p align="center">
  <img src="docs/screenshot-document-explorer.png" alt="Document Explorer signed in as HR, listing only the General and HR documents" width="750">
</p>

### Upload Document

The upload page accepts PDF, `.md`, and `.markdown` files up to 10 MiB by
default. Its department and sensitivity choices come from the authenticated API
policy. Department users can upload to their department and General, employees
can upload only to General, and C-level users can upload to every configured
department. All current roles can assign only the `internal` sensitivity.

The API repeats every authorization check; changing form fields manually cannot
broaden access. Upload owners can reindex or delete their documents, while the
C-level role can manage every upload. Exact content duplicates in the same
department and sensitivity return HTTP 409. Replacement/version relationships
are deliberately deferred: uploads never silently overwrite another document,
and each accepted record remains version 1.

<p align="center">
  <img src="docs/screenshot-upload.png" alt="Upload Document page with the allowed departments, 10 MB size limit, and department and sensitivity selectors" width="750">
</p>

### Admin Tools

Engineering and C-level users can trigger reindexing from the UI. The page also shows API health and runtime model/vector-store settings.

### Usage Analytics

The analytics page tracks session-local request counts, engine usage, request status, latency, answer length, and citation count. It is intended for local demos and lightweight validation, not durable production reporting.

### Security Lab

The Security Lab evaluates the same question under two selected demo roles and
renders their answers, traces, and source cards side-by-side. Presets demonstrate
Marketing versus HR on payroll, Employee versus HR on compensation, Marketing
versus Finance on financial results, and Engineering versus C-level on a mixed
department request. With the default 3B model, a role that can answer only part
of a mixed question usually declines it entirely rather than answering the part
it is allowed to see.

Because one side can contain information unavailable to the signed-in role, the
comparison API and page require the C-level demo account. This keeps the
explainability feature from becoming a cross-role data-access bypass. The
image at the top of this page shows the *Marketing vs Finance* preset.

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/healthz` | Service and index-readiness status |
| `GET` | `/version` | Runtime model and vector database settings |
| `GET` | `/login` | Validate Basic Auth credentials |
| `GET` | `/documents` | List documents authorized for the signed-in role |
| `GET` | `/documents/upload-policy` | Return the signed-in role's upload scopes and limits |
| `GET` | `/documents/{document_id}` | Read one authorized document |
| `POST` | `/documents/upload` | Validate, persist, extract, chunk, and index a PDF or Markdown upload |
| `POST` | `/documents/{document_id}/reindex` | Idempotently replace one manageable upload's vector chunks |
| `DELETE` | `/documents/{document_id}` | Delete vectors/file and retain an audit tombstone |
| `POST` | `/chat/rag` | Single-turn RAG answer generation |
| `POST` | `/chat/graph` | LangGraph answer generation with thread memory |
| `POST` | `/security-lab/compare` | C-level-only side-by-side evaluation under two demo roles |
| `POST` | `/admin/reindex` | Rebuild vector index from `resources/data` |

Example RAG request:

```bash
curl -u Peter:pete123 \
  -H "Content-Type: application/json" \
  -d '{"message":"What are the key components of the engineering architecture?"}' \
  http://localhost:8000/chat/rag
```

## Data Model and Access Control

Documents are organized by department:

```text
resources/data/
|-- engineering/
|-- finance/
|-- general/
|-- hr/
`-- marketing/
```

The access policy is defined in `app/policy.py`. Each known role maps to an allowed set of departments; unknown roles map to no access. Retrieval applies the role filter before content can reach the model and rechecks returned metadata defensively. Intent inference can narrow retrieval to an allowed department, but it never grants access or rejects a request.

Uploaded-document lifecycle metadata lives in SQLite rather than relying on the
vector database as the source of truth. The default Docker volume stores the
registry at `/app/data/uploads/registry.sqlite3` and server-generated files
under `/app/data/uploads/files/<document-id>/original.<ext>`. Neither location
is exposed by the API or committed to Git.

The synchronous ingestion flow is:

```text
authenticated upload -> validate size/type -> authorize scope -> registry pending
  -> server-controlled storage -> extract -> deterministic chunking
  -> embed -> replace document vectors -> verify count -> registry ready
```

PDF extraction uses PyMuPDF and records one-based page metadata. Scanned or
image-only PDFs fail with a clear OCR limitation; OCR and malware scanning are
not part of this demo. Markdown extraction removes common presentation syntax
and carries the nearest heading hierarchy into chunk and citation metadata.
Failures remain visible in the registry as `failed`, partial vectors are
removed, and only `ready` chunks can pass retrieval filters. Retrieved text is
also explicitly delimited as untrusted data in model prompts.

The retrieval order is:

```text
query -> embedding -> RBAC-filtered vector search -> vector threshold
      -> lexical threshold -> diversification -> optional reranking
      -> generation -> citation validation
```

Diversification permits up to three relevant chunks from one document so a multi-section answer does not lose necessary context.

## Security Scope

This is a local demonstration of access-controlled retrieval, not a deployable
service. The FastAPI layer is the only enforcement point, so the scope below
separates what the demo enforces from what it deliberately leaves out.

**Enforced and tested:**

- Retrieval filters by the role's departments and sensitivities inside the
  vector query, then rechecks the returned metadata. Unknown roles get no
  access, and a filter with an empty constraint raises an error instead of
  matching everything.
- Document reads, reindexing, and deletion return the same `404` for
  unauthorized and nonexistent IDs, so restricted documents cannot be
  enumerated. Upload scopes are rechecked by the API, not just the form.
- Graph-mode conversation threads are namespaced by the authenticated user.
  The Security Lab's cross-role comparison is limited to the C-level account.
- Retrieved text is delimited as untrusted data in prompts, and citations are
  validated against the sources that were actually retrieved.
- The deterministic evaluation suite measures unauthorized source and content
  leaks across the full role-by-department matrix. CI reruns it on every push
  and pull request and uploads the report as a build artifact; the
  [committed report](reports/security-evals/security-evaluation.md) comes from
  the last local `make security-report`.

**Deliberately out of scope:**

- **Authentication.** Demo passwords are published here and in the UI, so
  anyone who can reach the UI can sign in as any role, including C-level.
  `app/services/auth.py` also defines two test accounts (`Tony`, `Bruce`).
  HTTP Basic auth runs over plain HTTP, with no sessions, lockout, or MFA.
- **Backend services.** Qdrant and Ollama have no authentication; anyone who
  can reach Qdrant directly bypasses RBAC. Docker Compose therefore binds
  every published port to `127.0.0.1`, which keeps the whole stack reachable
  only from the machine running it.
- **Abuse limits.** There are no rate limits, upload quotas, or container
  resource limits. Chat generation and PDF parsing are CPU-intensive.
- **Upload trust.** Uploads are not scanned for malware or OCR'd. Any role can
  upload to General, and General content is retrieved for every role, so an
  uploaded document can carry prompt-injection text to other users; prompt
  delimiting reduces but does not eliminate that risk.
- **Consistency and state.** Upload records (SQLite) and vectors (Qdrant) are
  not reconciled automatically; if vector data is lost, uploads stay `ready`
  until reindexed. Graph-mode memory is held in-process and grows until the
  API restarts.

**Not intended for internet hosting.** Exposing it beyond localhost would need
at least TLS, a real identity provider, network isolation for Qdrant and
Ollama, rate limiting, and upload moderation.

## Configuration

Most runtime behavior is controlled through `.env`.

| Variable | Purpose |
| --- | --- |
| `VECTOR_DB` | Vector backend: `qdrant` or `chroma` |
| `QDRANT_URL` | Qdrant endpoint used by the API |
| `DATA_DIR` | Document root used during indexing |
| `EMBED_BACKEND` | Embedding provider: `local` or `openai` |
| `ST_MODEL` | Local sentence-transformer model |
| `OLLAMA_HOST` | Ollama server URL |
| `OLLAMA_MODEL` | Chat model used for answer generation |
| `AUTO_INDEX` | Rebuild the index on API startup; defaults to `1` |
| `INTENT_NARROWING` | Let inferred intent narrow retrieval within authorized departments |
| `QDRANT_SCORE_MIN` | Minimum Qdrant similarity score |
| `CHROMA_DIST_MAX` | Maximum Chroma cosine distance |
| `LEXICAL_MIN` | Minimum query-token overlap after vector retrieval |
| `MAX_CHUNKS_PER_DOCUMENT` | Diversification cap, constrained to `2`–`3` |
| `RERANK_CE` | Enable optional cross-encoder reranking |
| `PASSAGE_SELECTION` | Enable optional LLM passage selection; defaults to `0` |
| `USE_KEYWORD_FALLBACK` | Answer with extracted source sentences when the model declines; defaults to `0` |
| `UPLOAD_DIR` | Server-only directory for uploaded source files |
| `DOCUMENT_REGISTRY_PATH` | SQLite document registry path |
| `MAX_UPLOAD_BYTES` | Maximum accepted upload size in bytes; defaults to 10 MiB |
| `UPLOAD_CHUNK_SIZE` | Uploaded-document chunk size in words |
| `UPLOAD_CHUNK_OVERLAP` | Uploaded-document chunk overlap in words |

See `.env.example` for the full set of supported settings.

## Dependencies

`pyproject.toml` is the single source of truth and `uv.lock` pins every
package, so local development, CI, and both Docker images install identical
versions. Each image installs only its own extra (`api` or `web`). On Linux,
`torch` resolves to the CPU-only wheel from the PyTorch index, so the API image
does not download CUDA libraries.

```bash
make install          # sync .venv exactly to uv.lock (all extras + dev tools)
uv add --optional api <package>   # add a dependency and relock
make lock             # re-resolve after editing pyproject.toml by hand
```

Commit `uv.lock` together with any `pyproject.toml` change: CI and the Docker
builds run with `--locked` and fail if the two disagree.

## Testing

`make` targets run through `uv run`, which syncs the locked environment first.
To use an already-activated virtualenv instead, pass `RUN=` (for example,
`make test RUN=`).

Run every deterministic tier (no model, vector database, network, or indexed data required):

```bash
make test
```

Run one deterministic tier:

```bash
make test-unit
make test-integration
make test-security
```

Upload, extraction, registry, lifecycle, and retrieval tests use temporary
storage and deterministic vector/model fakes. They do not need Qdrant, Ollama,
or a downloaded embedding model.

Generate machine-readable JSON and human-readable Markdown security evidence:

```bash
make security-report
```

The generated report records measured case counts, policy-matrix passes and
failures, unauthorized source/content leaks, citation failures,
thread-isolation failures, and the observed leakage rate. Authorized matrix
cells and mixed-scope cases must return grounded evidence, so a broken retriever
cannot pass by returning a generic denial for every request.

GitHub Actions (`.github/workflows/ci.yml`) runs `make test` and
`make security-report` on Python 3.11 and 3.12 for every pull request and push
to `main`, uploads the security report as a build artifact, and builds both
Docker images.

The live model-dependent tier is isolated from the deterministic default. Start
the full stack, then invoke it explicitly:

```bash
E2E_API_URL=http://localhost:8000 make test-e2e
```

When explicitly selected, unavailable infrastructure is a failure rather than a
skip. This keeps local or CI orchestration responsible for provisioning the
model and vector services.

## Operational Notes

- The first local run may download the embedding model from Hugging Face and the chat model from Ollama.
- Docker Compose persists Qdrant, Ollama, uploads, and Hugging Face cache data in named volumes.
- The checked-in documents are synthetic sample data for demonstration and evaluation.
- Credentials are compared in constant time, and an invalid `BASIC_USERS_JSON` fails closed rather than falling back to the demo users. See [Security Scope](#security-scope) before using this pattern beyond a local demo.

### Resetting Demo Data

To reset one upload, use its authenticated `DELETE /documents/{document_id}`
endpoint. To erase every Docker-persisted upload and vector/model state for a
fully clean demo, run `docker compose down -v` and then start the stack again.
The latter also removes downloaded Ollama models and the Hugging Face cache, so
those assets will be downloaded again.

Qdrant is pinned to v1.20.3, which cannot read volumes written by older Qdrant
releases that used RocksDB storage. The container exits with
`unknown variant rocks_db`. Vectors are derived data, so reset only that volume
(find its name with `docker volume ls`) and restart:

```bash
docker compose down
docker volume rm rbac-rag-assistant-demo_qdrant_storage
docker compose up -d
```

`AUTO_INDEX=1` rebuilds the bundled documents on startup. Uploaded documents
keep their files and registry entries; restore their vectors with
`POST /documents/{document_id}/reindex`.

## Roadmap

- Document-level access control.
- Reconcile upload records with Qdrant automatically, and remove stale vectors
  when bundled documents change.
- Restrict or review uploads to General, which every role retrieves.
- Bounded, persistent Graph-mode conversation memory.
- Durable analytics and audit logging.
- Linting and type checking in CI.
- Optional hosted LLM and embedding providers.
- Additional evaluation coverage for retrieval quality and access-boundary behavior.

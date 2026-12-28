# Backend (target v1) — Phase 1 foundation

Local-first FastAPI backend for the RAG research assistant. **Phase 1
implements only the foundation:** typed configuration, authoritative
SQLite storage with versioned migrations and repositories, state
machines, structured logging, consistent API errors, and health
endpoints. The legacy Streamlit application (`../app.py`,
`../engine.py`, `../requirements.txt`) is untouched and still runnable;
ChromaDB, if present locally, remains a legacy backup only.

Explicitly **not** in Phase 1 (later roadmap phases): document parsing,
embeddings, Qdrant retrieval/indexing, reranking, generation/LLM calls,
React/Tauri UI, multi-paper reasoning, and GPU adaptation. External
providers are therefore reported as `not_initialized` by readiness —
never probed, never claimed ready, and with no placeholder methods
pretending to work. The pre-existing stdlib Ollama client
(`ragbot/providers/ollama.py`, extracted earlier) is unit-tested with a
fake transport but is **not yet wired into the application**; its
live-server test stays `integration`-marked and skipped without a
server.

## Setup

Requires Python 3.11+. The selected environment tool is [uv](https://docs.astral.sh/uv/)
(the lockfile `uv.lock` in this directory is committed; a plain
venv/pip install from `pyproject.toml` also works).

```bash
cd backend
uv sync --extra dev          # or: python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
cp .env.example .env         # then set RAG_LLM_MODEL to the exact tag from `ollama list`
```

Notes:

- There is deliberately **no default generation-model tag**: if
  `RAG_LLM_MODEL` is unset or still a documentation placeholder,
  generation-time code will refuse to run rather than invent a tag.
  Phase 1 itself starts fine with it unset (no generation yet).
- The backend starts with **no Ollama, Qdrant, or GPU present**. It
  binds to `127.0.0.1` by default; all-interface binds (`0.0.0.0`, `::`)
  are rejected as unsafe for this local-only service.

## Run

```bash
cd backend
uv run uvicorn ragbot.main:app --host 127.0.0.1 --port 8000
# or: python -m uvicorn ragbot.main:app --host 127.0.0.1 --port 8000
```

Endpoints (Phase 1):

| Route | Meaning |
|---|---|
| `GET /api/v1/health` | Process liveness only — touches no dependency. |
| `GET /api/v1/health/ready` | Dependency readiness. `200` only when SQLite is initialized and migrated; otherwise `503`. Ollama/Qdrant report `not_initialized` in this phase. |

All errors use one envelope:
`{"error": {"code": "...", "message": "...", "details": null}}`
(codes: `not_found`, `validation_error`, `http_error`,
`internal_error`). Every response carries an `X-Request-ID` header
(inbound value preserved, otherwise generated). Logs are one JSON
object per line on stdout (`timestamp`, `level`, `logger`, `message`).

On startup (lifespan, not import) the app creates the storage
directories, opens SQLite, and applies migrations; on shutdown it
releases the database handle.

## Configuration

All settings are typed and env-driven (`RAG_*`, see `.env.example`
for the annotated list). Storage locations derive from the
application-data root (`RAG_APP_DATA_DIR`, falling back to legacy
`RAG_DATA_DIR`):

| Setting | Default |
|---|---|
| `RAG_DATABASE_PATH` | `<app_data>/ragbot.sqlite3` (must end `.sqlite3`/`.db`) |
| `RAG_FILES_DIR` | `<app_data>/files` (content-addressed originals — later phase) |
| `RAG_RUNTIME_DIR` | `<app_data>/runtime` |

Contradictory layouts are rejected at startup, e.g. the database
inside the files directory, or identical/nested files+runtime dirs.

## Storage and migrations

SQLite (`sqlite3`, WAL mode, `foreign_keys=ON`, `busy_timeout=5000`,
`synchronous=NORMAL`, explicit `BEGIN IMMEDIATE` transactions) is the
authoritative store for documents, paper metadata, parent sections,
chunks (full text), chats/messages/citations, ingestion jobs, index
manifests, and settings. **No embeddings/vectors are stored in
SQLite** — the later Qdrant index is rebuildable from chunk text here.

Migrations live in `ragbot/storage/migrations.py` as an ordered,
append-only list of `(version, name, sql)`; each runs in one
transaction together with its `schema_migrations` row, re-runs are
idempotent no-ops, and data survives re-migration. Never edit an
applied migration — append the next version.

Repositories (`ragbot/storage/{documents,jobs,chats,catalog}.py`) own
all SQL/transactions; route functions (later phases) will depend on
them, not on `sqlite3`. Integrity is enforced by both layers:
foreign keys, uniqueness (content hash, per-document chunk/parent and
message ordinals, DOI, one active job per document, one active index
manifest), CHECKs (1-based all-or-none page ranges, bbox ordering,
status/kind enumerations), and validated state machines in
`ragbot/storage/states.py`. In particular, documents are always
created `queued` and can reach `ready` only by walking
`queued → parsing → chunking → embedding → indexing → ready`
(failures require an error message; `failed → queued` is the retry
edge). IDs are caller-supplied in this phase (services in later
phases generate them).

## Tests and checks

Tests use temporary directories/databases only; live-Ollama checks are
`integration`-marked and skip when no server is reachable.

```bash
cd backend
uv run pytest -q                 # unit tests (incl. API/storage); integration skips without Ollama
uv run pytest -q -m integration  # opt-in: local Ollama version/tags only, never downloads models
uv run ruff check .
uv run ruff format --check .
uv run mypy ragbot
```

Equivalent without uv: replace `uv run` with the venv's interpreter,
e.g. `.venv/bin/python -m pytest -q` from the repository root venv.

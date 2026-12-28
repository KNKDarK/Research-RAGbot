# Backend (target v1) — Phases 1–3

Local-first FastAPI backend for the RAG research assistant. **Phase 1**
built the foundation: typed configuration, authoritative SQLite storage
with versioned migrations and repositories, state machines, structured
logging, consistent API errors, and health endpoints. **Phase 2 added
durable document ingestion:** content-addressed file storage (imported
originals hashed incrementally and stored by SHA-256, exact duplicates
idempotent), TXT/Markdown/PyMuPDF parsing into structured blocks, and
parent/child chunking persisted in SQLite. **Phase 3 adds embeddings +
durable Qdrant indexing:** the standalone worker embeds child chunks
(BGE-M3 via Ollama by default) into versioned Qdrant collections behind
an atomic alias, verifies exact point counts, and only then marks
documents `ready`. Index version identity is a fingerprint of everything
affecting vector compatibility; configuration changes require an
explicit rebuild (never a silent overwrite of the active collection).

Explicitly **not yet** (later roadmap phases): retrieval/search
endpoints, reranking, generation/LLM calls in the app, React/Tauri UI,
multi-paper reasoning, hybrid retrieval/FTS5, and GPU adaptation. The
Ollama generation client exists but is unused by the app (`RAG_LLM_MODEL`
is not required for indexing or startup). The legacy Streamlit
application (`../app.py`, `../engine.py`, `../requirements.txt`) is
untouched; ChromaDB, if present locally, remains a legacy backup only —
its vectors are never reused with BGE-M3.

## External services (bring your own)

The backend **starts and serves imports/status with neither service
running**. For real indexing you need, on your own machine:

- **Ollama** serving the configured embedding model. Pull it yourself
  (the backend never downloads or pulls models):
  `ollama pull bge-m3` (only if you want BGE-M3; `RAG_EMBED_MODEL`
  selects the tag, dimension is discovered by probing, never assumed).
- **Qdrant in server mode** (local/embedded mode is not used):
  `cd backend && docker compose -f docker-compose.qdrant.yml up -d`
  publishes REST on `127.0.0.1:6333` only, with a named volume.
  Equivalent manual run: `docker run -p 127.0.0.1:6333:6333 -v qdrant_data:/qdrant/storage qdrant/qdrant:v1.11.3`.

When a service is unavailable: parsing/chunking continues; documents
park at `awaiting_indexing` and indexing defers (visible in logs,
`/api/v1/index/status`, and readiness) until the service returns.
Failures *during* indexing fail that job+document with the real error;
retry converges on the same deterministic points.

## Setup

Requires Python 3.11+. The selected environment tool is [uv](https://docs.astral.sh/uv/)
(the lockfile `uv.lock` in this directory is committed; a plain
venv/pip install from `pyproject.toml` also works).

```bash
cd backend
uv sync --extra dev          # or: python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
cp .env.example .env         # then set RAG_LLM_MODEL to the exact tag from `ollama list` (generation only; not needed for indexing)
```

Notes:

- There is deliberately **no default generation-model tag**: if
  `RAG_LLM_MODEL` is unset or still a documentation placeholder,
  generation-time code will refuse to run rather than invent a tag.
  Indexing/startup never require it.
- The backend starts with **no Ollama, Qdrant, or GPU present**. It
  binds to `127.0.0.1` by default; all-interface binds (`0.0.0.0`, `::`)
  are rejected as unsafe for this local-only service.

## Run

```bash
cd backend
uv run uvicorn ragbot.main:app --host 127.0.0.1 --port 8000
# or: python -m uvicorn ragbot.main:app --host 127.0.0.1 --port 8000
```

The worker is a **separate process** running both durable loops
(parsing, then indexing; SQLite rows are the queue — the API never
processes jobs inline):

```bash
cd backend
uv run python -m ragbot.worker          # poll forever
uv run python -m ragbot.worker --once   # drain claimable jobs, then exit
uv run python -m ragbot.index_admin status    # operational index status (JSON, read-only)
uv run python -m ragbot.index_admin activate  # initial activation (idempotent; workers also do this on first use)
uv run python -m ragbot.index_admin rebuild   # explicit rebuild after embedding-config changes
uv run python -m ragbot.index_admin clear-maintenance  # operator escape hatch
```

First real indexing looks like: start Ollama (with the embed model
pulled) + Qdrant, import documents, run the worker. The first indexing
pass activates an empty versioned collection, then documents walk
`awaiting_indexing → embedding → indexing → ready`. After changing
`RAG_EMBED_MODEL` (or similar), run `index_admin rebuild`: it pauses
indexing (maintenance mode), builds a separate staging collection,
validates exact counts, switches the alias atomically, and keeps the
old collection. Chunking-configuration changes are refused (they
require re-import — see `specs/phase-3-indexing/spec.md`).

Endpoints:

| Route | Meaning |
|---|---|
| `GET /api/v1/health` | Process liveness only — touches no dependency, never probes. |
| `GET /api/v1/health/ready` | Dependency readiness. `200` when SQLite is initialized+migrated (indexing degradation is reported per-dependency, not fatal). Ollama/Qdrant are probed live; the `index` capability reports `ready`/`unavailable`/`not_configured`/`not_initialized`/`rebuild_required`. |
| `POST /api/v1/documents/import` | Multipart import (`file` required; `origin` default `uploaded`, `collection_id` default `default`). `201` new / `200` exact duplicate. Unsafe names/extensions → `422`. |
| `GET /api/v1/documents` | List documents (`collection_id`, `status`, `limit` filters). |
| `GET /api/v1/documents/{id}` | Document detail with **measured** parent/chunk counts and embedding/index versions once indexed. |
| `GET /api/v1/documents/{id}/jobs` | Ingestion jobs for a document, newest first. |
| `GET /api/v1/ingestion-jobs/{id}` | One job's durable status (attempts, error, timestamps, measured counts). |
| `GET /api/v1/index/status` | Active index version/collection/alias, embedding model + dimension, measured counts, `config_matches`, `rebuild_required`, maintenance mode, Qdrant reachability. Read-only; `503` only when the database is uninitialized. |

All errors use one envelope:
`{"error": {"code": "...", "message": "...", "details": null}}`
(codes: `not_found`, `validation_error`, `http_error`,
`internal_error`). Every response carries an `X-Request-ID` header
(inbound value preserved, otherwise generated). Logs are one JSON
object per line on stdout (`timestamp`, `level`, `logger`, `message`).

On startup (lifespan, not import) the app creates the storage
directories, opens SQLite, and applies migrations; on shutdown it
releases the database handle.

Reported statuses are honest: `awaiting_indexing` = parsed+chunked,
waiting for indexing; `ready` only after verified Qdrant points +
consistent SQLite stamps. No progress percentages anywhere.

## Configuration

All settings are typed and env-driven (`RAG_*`, see `.env.example`
for the annotated list). Storage locations derive from the
application-data root (`RAG_APP_DATA_DIR`, falling back to legacy
`RAG_DATA_DIR`):

| Setting | Default |
|---|---|
| `RAG_DATABASE_PATH` | `<app_data>/ragbot.sqlite3` (must end `.sqlite3`/`.db`) |
| `RAG_FILES_DIR` | `<app_data>/files` (content-addressed originals: `ab/cd/<sha256><ext>`) |
| `RAG_RUNTIME_DIR` | `<app_data>/runtime` |

Contradictory layouts are rejected at startup, e.g. the database
inside the files directory, or identical/nested files+runtime dirs.

Worker settings (Phase 2 parsing): `RAG_INGESTION_LEASE_SECONDS`
(120), `RAG_INGESTION_POLL_INTERVAL_SECONDS` (1.0, > 0),
`RAG_INGESTION_MAX_ATTEMPTS` (3).

Indexing settings (Phase 3):

| Setting | Default | Meaning |
|---|---|---|
| `RAG_EMBED_MODEL` | `bge-m3` | Embedding model tag (exact; never pulled by the backend). |
| `RAG_QDRANT_URL` | `http://127.0.0.1:6333` | Qdrant server (REST). |
| `RAG_QDRANT_COLLECTION_ALIAS` | `ragbot_chunks` | Stable alias over versioned collections. |
| `RAG_EMBEDDING_TIMEOUT_SECONDS` | `60` | Embed request timeout. |
| `RAG_QDRANT_TIMEOUT_SECONDS` | `30` | Qdrant request timeout. |
| `RAG_EMBEDDING_BATCH_SIZE` | `32` | Bounded embed batch (1..1024). |
| `RAG_QDRANT_UPSERT_BATCH_SIZE` | `64` | Bounded upsert batch (1..1024). |
| `RAG_INDEXING_LEASE_SECONDS` | `300` | Indexing job lease. |
| `RAG_INDEXING_POLL_INTERVAL_SECONDS` | `1.0` | Indexing loop poll (must be > 0). |
| `RAG_INDEXING_MAX_ATTEMPTS` | `3` | Indexing stale-lease attempt budget. |

Chunking uses `RAG_CHILD_CHUNK_SIZE` 350 / `RAG_CHILD_CHUNK_OVERLAP`
50 / `RAG_PARENT_TARGET_SIZE` ~1200 counted in **word tokens** — a
documented approximation (maximal `\w+` runs or single non-word
characters), never described as characters or model tokens. Changing
chunking settings changes the index fingerprint and requires
re-import + rebuild (rebuild refuses such changes).

## Storage and migrations

SQLite (`sqlite3`, WAL mode, `foreign_keys=ON`, `busy_timeout=5000`,
`synchronous=NORMAL`, explicit `BEGIN IMMEDIATE` transactions) is the
authoritative store for documents, paper metadata, parent sections,
chunks (full text), chats/messages/citations, ingestion jobs, index
manifests, and settings. **No embeddings/vectors are stored in
SQLite** — the Qdrant index is rebuildable from chunk text here, and
Qdrant payloads never contain chunk text either.

Migrations live in `ragbot/storage/migrations.py` as an ordered,
append-only list; never edit an applied migration. Schema v2
(`awaiting_indexing_and_job_leases`) added the `awaiting_indexing`
status, nullable pre-indexing fields, and job lease columns. Phase 3
needed **no new migration**: `index_manifests` (version, collection,
dimension, counts, status) plus `metadata_json` (fingerprint
components, alias, validation, activation marker) covers versioning.

Repositories (`ragbot/storage/{documents,jobs,chats,catalog}.py`) own
all SQL/transactions; services (`ragbot/ingestion/`) and route
functions depend on them, not on `sqlite3`. Documents walk
`queued → parsing → chunking → awaiting_indexing → embedding →
indexing → ready` (failures require an error message; `failed →
queued` is the retry edge). Parsing is format-specific and honest:
TXT/Markdown (heading-aware), PyMuPDF per-page for digital PDFs;
encrypted/no-text-layer PDFs fail explicitly (**OCR is not
available**). A Docling boundary exists but is not installed/selected
by default.

Index versioning/recovery rules (full protocol in
`specs/phase-3-indexing/spec.md`): deterministic point ids
(uuid5 of index version + chunk id) make retries converge; `ready`
is written only after an exact Qdrant count verifies; activation and
rebuild switch the Qdrant alias atomically *before* the SQLite
commit and are reconciled on worker startup if interrupted; failed
rebuilds are resumable and never disturb the serving collection;
superseded collections are retained.

## Tests and checks

Tests use temporary directories/databases and fake providers; no
Ollama/Qdrant/GPU is required. Real-server checks are
`integration`-marked and self-skip when unreachable — a skip is
**not** verification; only a passing run against your real services
verifies real BGE-M3/Qdrant behaviour (nothing is downloaded; the
Qdrant test creates and cleans up only its own random-named
collection/alias).

```bash
cd backend
uv run pytest -q                 # unit tests (incl. API/storage/indexing fakes); integration skips without servers
uv run pytest -q -m integration  # opt-in: real Ollama (metadata + embed-if-model-present) and Qdrant round-trip
uv run ruff check .
uv run ruff format --check .
uv run mypy ragbot
```

Equivalent without uv: replace `uv run` with the venv's interpreter,
e.g. `.venv/bin/python -m pytest -q` from the repository root venv.

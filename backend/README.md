# Backend (target v1) — Phases 1–6B

Local-first FastAPI backend for the RAG research assistant. **Phase 1**
built the foundation: typed configuration, authoritative SQLite storage
with versioned migrations and repositories, state machines, structured
logging, consistent API errors, and health endpoints. **Phase 2 added
durable document ingestion:** content-addressed file storage (imported
originals hashed incrementally and stored by SHA-256, exact duplicates
idempotent), TXT/Markdown/PyMuPDF parsing into structured blocks, and
parent/child chunking persisted in SQLite. **Phase 3 adds embeddings +
durable Qdrant indexing:** the standalone worker embeds child chunks
(via the app-managed embedded embedding provider) into versioned Qdrant collections behind
an atomic alias, verifies exact point counts, and only then marks
documents `ready`. Index version identity is a fingerprint of everything
affecting vector compatibility; configuration changes require an
explicit rebuild (never a silent overwrite of the active collection).
**Phase 4A adds hybrid retrieval + parent-aware evidence** (no
generation): `POST /api/v1/search` fuses Qdrant dense candidates with
SQLite FTS5 lexical candidates via reciprocal-rank fusion,
revalidates every candidate against authoritative SQLite state, and
returns bounded evidence blocks labelled `E1…En` mapped to stable
chunk/document ids — ready for Phase 4B cited generation. **Phase
4B connects retrieval to the exact bundle generation model:** chats
persist durably, answers stream over SSE from grounded evidence only,
citations are backend-validated against the evidence supplied for
that answer, and terminal states (completed/cancelled/failed/
interrupted) are persisted honestly. No evidence → the model is not
called and a deterministic insufficient-evidence answer is stored.
**Phase 5A adds a reproducible retrieval evaluation harness**
(versioned datasets, deterministic hit/recall/MRR metrics, JSON
reports, baseline comparison) measuring the Phase 4A pipeline
unchanged. **Phase 5B adds optional local cross-encoder
reranking** (off by default, CPU-bounded top-N, explicit RRF
fallback on any failure) with A/B evaluation against 5A baselines.

Explicitly **not yet** (later roadmap phases): query
rewriting/follow-up handling (questions are answered standalone
against persistent history), chat streaming beyond SSE, React/Tauri
UI, multi-paper reasoning, and GPU adaptation. Generation and embedding identities come only from the verified
runtime bundle (`RAG_RUNTIME_BUNDLE_DIR`); startup, import, and
search work without valid artifacts, but generation/indexing fail
closed (`MODEL_ARTIFACT_BLOCKED` / `EMBEDDING_ARTIFACT_BLOCKED`). The legacy Streamlit
application (`../app.py`, `../engine.py`, `../requirements.txt`) is
untouched; ChromaDB, if present locally, remains a legacy backup only —
its vectors are never reused with the embedded embedding model.

## External services (bring your own)

The backend **starts and serves imports/status with neither bundle
artifacts nor Qdrant present**. For real indexing/generation you
need, on your own machine:

- **A verified embedded runtime bundle** at `RAG_RUNTIME_BUNDLE_DIR`
  (default `<data_dir>/runtime-bundle`): a `bundle-manifest.json` plus
  hash-verified llama.cpp runtime executable (+ native libraries),
  generation GGUF model, and embedding artifacts, all supplied by the
  operator. The backend never downloads, pulls, or invents artifacts;
  missing/invalid ones fail closed with `MODEL_ARTIFACT_BLOCKED` /
  `EMBEDDING_ARTIFACT_BLOCKED` (see `ragbot/runtime/bundle.py`).
- **Qdrant in server mode** (local/embedded mode is not used):
  `cd backend && docker compose -f docker-compose.qdrant.yml up -d`
  publishes REST on `127.0.0.1:6333` only, with a named volume.
  Equivalent manual run: `docker run -p 127.0.0.1:6333:6333 -v qdrant_data:/qdrant/storage qdrant/qdrant:v1.11.3`.

When the embedded embedding artifacts or Qdrant are unavailable:
parsing/chunking continues; documents park at `awaiting_indexing` and
indexing defers (visible in logs, `/api/v1/index/status`, and
readiness) until they become available.
Failures *during* indexing fail that job+document with the real error;
retry converges on the same deterministic points.

## Setup

Requires Python 3.11+. The selected environment tool is [uv](https://docs.astral.sh/uv/)
(the lockfile `uv.lock` in this directory is committed; a plain
venv/pip install from `pyproject.toml` also works).

```bash
cd backend
uv sync --extra dev          # or: python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
cp .env.example .env         # then set RAG_RUNTIME_BUNDLE_DIR to your verified embedded bundle (see External services)
```

Notes:

- There is deliberately **no default model**: generation/embedding
  identities come only from the bundle manifest. Absent or invalid
  artifacts block generation/indexing with `MODEL_ARTIFACT_BLOCKED` /
  `EMBEDDING_ARTIFACT_BLOCKED` rather than falling back to downloads,
  remote APIs, or test fakes. Startup/import/search still work.
- The backend starts with **no bundle artifacts, Qdrant, or GPU present**. It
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

First real indexing looks like: supply a verified embedded bundle
(embedding artifacts on disk) + start Qdrant, import documents, run
the worker. The first indexing
pass activates an empty versioned collection, then documents walk
`awaiting_indexing → embedding → indexing → ready`. After changing
the bundle's embedding identity (model/revision/artifacts/
preprocessing), run `index_admin rebuild`: it pauses
indexing (maintenance mode), builds a separate staging collection,
validates exact counts, switches the alias atomically, and keeps the
old collection. Chunking-configuration changes are refused (they
require re-import — see `specs/phase-3-indexing/spec.md`).

Endpoints:

| Route | Meaning |
|---|---|
| `GET /api/v1/health` | Process liveness only — touches no dependency, never probes. |
| `GET /api/v1/health/ready` | Dependency readiness. `200` when SQLite is initialized+migrated (indexing/retrieval degradation is reported per-dependency, not fatal). Dependencies: `sqlite`; `embedding` (ready/blocked/unavailable from bundle validation); `qdrant` (probed live); `index` (`ready`/`unavailable`/`blocked`/`not_initialized`/`rebuild_required`); `retrieval` (SQLite FTS5 probe); `generation` (from the embedded sidecar supervisor — probing never launches it); `reranking`. Readiness here is *request-serving* readiness, not warm-model residency: `generation: ready` means startup validation succeeded and a request can be accepted (cold-waking the sidecar from `stopped`); `starting`/`unloading` are reported verbatim, never as `ready`, and without a supervisor the embedded dependencies never report `ready` from bundle presence alone (only the cached startup validation is consulted — nothing is re-hashed per request). Warm state lives in `GET /api/v1/runtime` (`generation_runtime.state`, `model_resident`), where runtime `ready` requires health + ownership checks to pass. |
| `POST /api/v1/search` | Hybrid retrieval (Phase 4A). Body: `query` (required, non-empty), optional `document_ids`, `origin` (`preloaded`/`uploaded`), `limit`. Returns bounded parent-aware evidence labelled `E1…En` with chunk/document mapping, applied scope, diagnostics, and timing. Read-only; never loads the generation model. Errors: `422 validation_error`, `409 rebuild_required`, `503 index_unavailable`/`service_not_ready`/`retrieval_unavailable`. |
| `POST /api/v1/documents/import` | Multipart import (`file` required; `origin` default `uploaded`, `collection_id` default `default`). `201` new / `200` exact duplicate. Unsafe names/extensions → `422`. |
| `GET /api/v1/documents` | List documents (`collection_id`, `status`, `limit` filters). |
| `GET /api/v1/documents/{id}` | Document detail with **measured** parent/chunk counts and embedding/index versions once indexed. |
| `GET /api/v1/documents/{id}/jobs` | Ingestion jobs for a document, newest first. |
| `GET /api/v1/ingestion-jobs/{id}` | One job's durable status (attempts, error, timestamps, measured counts). |
| `POST /api/v1/chats` | Create a chat (`title` optional). `201`. |
| `GET /api/v1/chats` | List chats (newest activity first; `limit`/`offset`). |
| `GET /api/v1/chats/{id}` | Chat detail with messages; citations resolved from SQLite at read time. `404` unknown chat. |
| `GET /api/v1/chats/{id}/messages` | Paged message history (`limit`/`offset`). |
| `POST /api/v1/chat/stream` | SSE answer stream. Body: `chat_id`, `query`, `client_request_id` (required idempotency key), optional `document_ids`/`origin`/`limit` (same scope semantics as search). Events: `status` → `evidence` → `token`* → `done`\|`cancelled`\|`error`. Pre-stream failures use the HTTP envelope (`409 generation_not_configured`, `503 generation_busy`/`index_unavailable`, `409 rebuild_required`, `404 chat_not_found`). |
| `POST /api/v1/chats/{id}/cancel` | Cooperative cancellation by `request_id` (from the stream's first events/done). `404` unknown request. |
| `GET /api/v1/evidence/{chunk_id}` | Authoritative evidence detail for inspection: child text, bounded parent text, filename/title, origin, section, pages, parser/index metadata. `ready` documents only, else `404`; never file paths. |
| `GET /api/v1/index/status` | Active index version/collection/alias, embedding model + dimension, measured counts, `config_matches`, `rebuild_required`, maintenance mode, Qdrant reachability. Read-only; `503` only when the database is uninitialized. |

All errors use one envelope:
`{"error": {"code": "...", "message": "...", "details": null}}`
(codes: `not_found`, `validation_error`, `http_error`,
`internal_error`, plus search-specific `rebuild_required`,
`index_unavailable`, `service_not_ready`, `retrieval_unavailable`,
and generation-specific `generation_not_configured`,
`generation_busy`, `generation_unavailable`, `chat_not_found`,
`client_request_id_conflict`, `request_in_progress`,
`generation_request_not_found`, `evidence_not_found`, with an
actionable `details.hint` where relevant). Every response
carries an `X-Request-ID` header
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
| `RAG_RUNTIME_BUNDLE_DIR` | `<data_dir>/runtime-bundle` | Operator-supplied verified embedded bundle (manifest + llama.cpp runtime + generation GGUF + embedding artifacts). Nothing is ever downloaded. |
| `RAG_QDRANT_URL` | `http://127.0.0.1:6333` | Qdrant server (REST). |
| `RAG_QDRANT_COLLECTION_ALIAS` | `ragbot_chunks` | Stable alias over versioned collections. |
| `RAG_EMBEDDING_TIMEOUT_SECONDS` | `60` | Embed request timeout. |
| `RAG_QDRANT_TIMEOUT_SECONDS` | `30` | Qdrant request timeout. |
| `RAG_EMBEDDING_BATCH_SIZE` | `32` | Bounded embed batch (1..1024). |
| `RAG_QDRANT_UPSERT_BATCH_SIZE` | `64` | Bounded upsert batch (1..1024). |
| `RAG_INDEXING_LEASE_SECONDS` | `300` | Indexing job lease. |
| `RAG_INDEXING_POLL_INTERVAL_SECONDS` | `1.0` | Indexing loop poll (must be > 0). |
| `RAG_INDEXING_MAX_ATTEMPTS` | `3` | Indexing stale-lease attempt budget. |

Retrieval settings (Phase 4A):

| Setting | Default | Meaning |
|---|---|---|
| `RAG_DENSE_CANDIDATES` | `30` | Qdrant candidates per search. |
| `RAG_LEXICAL_CANDIDATES` | `30` | FTS5 candidates per search. |
| `RAG_FINAL_EVIDENCE_BLOCKS` | `6` | Default evidence items per search. |
| `RAG_EVIDENCE_TOKEN_BUDGET` | `4500` | Word-token budget for evidence text (approximation — see below). |
| `RAG_RRF_RANK_CONSTANT` | `60` | Reciprocal-rank fusion constant k (must be > 0). |
| `RAG_RERANKER_ENABLED` | `false` | Phase 5B: opt-in cross-encoder reranking (needs optional `sentence-transformers`); failures fall back to RRF with degraded diagnostics. |
| `RAG_RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Local cross-encoder model id (loaded lazily on first use when enabled). |
| `RAG_RERANK_CANDIDATES` | `12` | Phase 5B: bounded top-N revalidated candidates reranked per search (> 0). |
| `RAG_RERANK_BATCH_SIZE` | `4` | Phase 5B: cross-encoder scoring batch size (1..1024). |
| `RAG_RERANK_CONCURRENCY` | `1` | Phase 5B: max concurrent model invocations (1..4; default fully serialised CPU inference). |
| `RAG_RERANKER_MODEL_PATH` | *(unset)* | Phase 5B hardening: explicit local model directory (offline snapshot). Required for enabled reranking to be available; never record/expose it in reports. |
| `RAG_MULTI_PAPER_MIN_PAPERS` | `2` | Phase 6A: minimum explicitly selected papers per evidence request. |
| `RAG_MULTI_PAPER_MAX_PAPERS` | `12` | Phase 6A: maximum explicitly selected papers per evidence request. |
| `RAG_MULTI_PAPER_MAX_SUBQUESTIONS` | `3` | Phase 6A: maximum caller-supplied subquestion facets per request. |
| `RAG_MULTI_PAPER_MAX_TASKS` | `36` | Phase 6A: maximum paper × facet retrieval tasks per request. |
| `RAG_MULTI_PAPER_PER_PAPER_LIMIT` | `4` | Phase 6A: default (and maximum) evidence blocks per paper. |
| `RAG_MULTI_PAPER_TOTAL_LIMIT` | `36` | Phase 6A: maximum evidence blocks in one bundle. |
| `RAG_MULTI_PAPER_CONCURRENCY` | `1` | Phase 6A: fan-out concurrency bound (validated 1..4; execution is sequential regardless). |
| `RAG_MULTI_PAPER_NOTES_MAX_PAPERS_PER_CALL` | `4` | Phase 6B: maximum papers per evidence-note extraction call. |
| `RAG_MULTI_PAPER_MAX_DEFERRED_ROUNDS` | `2` | Phase 6B: maximum deferred-evidence processing rounds after the primary notes pass. |
| `RAG_MULTI_PAPER_DEFERRED_PER_ROUND` | `4` | Phase 6B: deferred chunks presented per paper per round. |
| `RAG_RETRIEVAL_MAX_RESULTS` | `25` | Server-side cap on evidence items (1..100; larger requests are capped). |
| `RAG_LLAMA_IDLE_UNLOAD_SECONDS` | `120` | Idle-unload delay for the embedded generation sidecar (`0` disables; otherwise 10..86400). The owned process is terminated (never suspended) after the delay and cold-woken on the next request. |
| `RAG_GENERATION_TIMEOUT_SECONDS` | `120` | Generation request/stream timeout (> 0). |
| `RAG_GENERATION_SLOTS` | `1` | Concurrent streamed answers in this process (1..8); excess → `503 generation_busy`. |
| `RAG_NUM_CTX` / `RAG_NUM_PREDICT` / `RAG_TEMPERATURE` | `4096` / `768` / `0.1` | Embedded llama.cpp generation options (CPU-safe defaults). Oversized prompts fail closed with `CONTEXT_BUDGET_EXCEEDED` — never silently truncated. |
| `RAG_CPU_THREADS` | *(auto)* | Sidecar CPU threads; auto prefers physical cores minus a reserve of 2, never below 1 worker. |
| `RAG_LLAMA_BATCH_SIZE` / `RAG_LLAMA_MICRO_BATCH_SIZE` / `RAG_LLAMA_MMAP_ENABLED` | `128` / `32` / `true` | Sidecar launch batching / memory-mapping (CPU-safe defaults). |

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
Schema v4 (`generation_requests_and_message_status`, Phase 4B)
adds the durable `generation_requests` table (idempotency key
`UNIQUE(chat_id, client_request_id)`, lifecycle
`running → completed|cancelled|failed|interrupted`) and a terminal
`status` column on `messages` (assistant rows only). Schema v3
(`chunks_fts5_lexical_index`, Phase 4A) adds an
**external-content FTS5 table** `chunks_fts` over `chunks.text`
(authoritative text stays only in `chunks`; the FTS index holds just
inverted structures), backfills existing chunks via
`VALUES('rebuild')`, and adds insert/delete/update-of-text sync
triggers so reparse/retry can never leave stale entries. The
migration never touches Qdrant. FTS5 availability is probed
explicitly (`fts5_available`) — if a SQLite build lacks FTS5, the
lexical leg degrades with a named error instead of silently
full-scanning in Python.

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

## Retrieval (Phase 4A)

`POST /api/v1/search` runs two legs against the **active** index and
fuses them by reciprocal-rank fusion (RRF):

```
score(chunk) = Σ 1 / (RAG_RRF_RANK_CONSTANT + rank_leg)   (default k=60)
```

- **Dense leg** — the query is embedded verbatim (same serialization
  as indexing), validated finite and dimension-equal to the active
  manifest, and searched server-side via the validated collection
  alias (the alias must point at the active collection, otherwise the
  search refuses with `index_unavailable` rather than querying a
  stale collection). Filters (`document_id`, `origin`) are applied
  server-side; hits return ids/scores only — text comes from SQLite.
- **Lexical leg** — FTS5 `MATCH` over `chunks_fts`. Raw user text is
  tokenized and every token emitted as a quoted phrase, so quotes,
  colons, parentheses, `AND`/`OR`/`NEAR` and `*` are literal text,
  never FTS5 syntax. SQL enforces `ready` documents stamped with the
  active index version, plus the same scope filters. BM25 order with
  a rowid tiebreak.
- **Fusion** — by `chunk_id`, accumulating both legs (raw dense and
  BM25 scores are never normalized-and-added). Ordering is fused
  score desc, then `chunk_id` — deterministic. Per-leg rank/score
  diagnostics ride along on each evidence item.
- **Revalidation** — every candidate is re-checked in SQLite
  (document `ready`, chunk stamped with the active version, scope
  re-applied). Qdrant payloads are never trusted for visibility, so
  merging legs can never bypass filters or resurrect
  queued/failed/awaiting documents.
- **Parent-aware evidence** — items carry `E1…En` labels mapped to
  stable chunk/document ids, filename/title, origin, section, page
  range, and either child or (once per response) parent text; later
  siblings of an included parent fall back to child text with
  `parent_label` pointing at the item that carried the parent. The
  token budget is the Phase 2 **word-token approximation** — an
  honest sizing estimate, not exact Qwen/BGE tokenizer counts. It is
  never silently exceeded: complete items are preferred, an
  un-fittable first item is truncated on a token boundary and marked
  `truncated`, and oversized parents fall back to their child chunk.
  Missing page/section metadata stays `null`.
- **Degradation is explicit** — a failed leg sets `degraded: true`
  with bounded `dense_error`/`lexical_error` text while the other
  leg still serves evidence; an empty leg is not a failure. No
  active index → `503 index_unavailable`; fingerprint conflict →
  `409 rebuild_required`. Retrieval is read-only (no alias/manifest/
  vector mutation) and never loads the generation model.

`document_ids` semantics: omitted = all ready documents; **empty
list = validation error (never "all")**; unknown ids match nothing;
duplicates collapse.

Example:

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "zephyrquill turbine", "origin": "uploaded", "limit": 6}'
```

Manual live verification (your machine, services already running;
nothing is pulled or downloaded by the backend):

```bash
cd backend
docker compose -f docker-compose.qdrant.yml up -d   # Qdrant on 127.0.0.1:6333
# artifacts already on disk via RAG_RUNTIME_BUNDLE_DIR (nothing is downloaded)
uv run pytest -q -m integration                      # real FTS5 + Qdrant search + end-to-end (self-skips missing services)
```

## Retrieval evaluation (Phase 5A)

Evaluation comes **before** reranking on purpose: without labelled
queries and a pinned baseline, a future reranker (or any ranking
change) cannot be shown to help or regress — per query, not just on
average — and infrastructure failures can masquerade as poor
retrieval. The harness measures the Phase 4A pipeline exactly as
shipped; it changes no production ranking behaviour.

### Dataset format

Versioned JSON (`format_version: 1`). Loading is strict: unknown
fields, duplicate query ids, duplicate gold ids, empty queries,
empty scope lists (empty never means "all"), invalid origins, and
labelled queries without gold are rejected. Chunk gold and document
gold are separate metric families; `acceptable_chunk_ids` are
explicit substitutes reported separately; `labelled: false` marks
an unlabelled diagnostic excluded from aggregates. Relevance is
never inferred from LLM answers.

```json
{
  "format_version": 1,
  "name": "my-papers",
  "revision": "1",
  "description": "Manually labelled questions over my paper library.",
  "corpus": "papers-2026-12-index-idx-xxxx (active index at labelling time)",
  "methodology": "Labelled by reading the chunks; gold ids exported from SQLite.",
  "synthetic": false,
  "queries": [
    {
      "query_id": "smith2023-method-1",
      "query": "How did Smith et al. estimate the treatment effect?",
      "relevant_chunk_ids": ["chunk-<id-from-sqlite>"],
      "acceptable_chunk_ids": [],
      "relevant_document_ids": ["doc-<smith-2023-id>"],
      "document_ids": null,
      "origin": null,
      "category": "single-paper-lookup",
      "tags": ["methods"],
      "notes": "Answer passage is in the Methods section, chunk 4.",
      "labelled": true
    }
  ]
}
```

The report records the dataset **content hash** (SHA-256 of the
file), so a baseline is only comparable against the identical
dataset revision.

### Metrics

Macro-averaged over eligible labelled, successfully evaluated
queries (valid zero-result queries count as zeros; failed queries
are excluded and reported separately, never scored as zero):

- chunk and document (separately): hit rate@k, recall@k
  (`|G ∩ P@k| / |G|`), MRR@k for k ∈ {1, 3, 6, 10} — reciprocal
  rank is 0 when no relevant item is within k;
- query counts (total/evaluated/failed/zero-result/degraded/
  truncated), evidence-count distribution, parent-expanded count
  (expansion never inflates recall: evidence counts by child id);
- latency p50/p95, nearest-rank method, descriptive only — never a
  pass/fail gate, and fake-mode numbers prove nothing about real
  provider latency.

Candidate-pool recall is reported as **unavailable**: retrieval
diagnostics expose candidate counts, not pre-evidence ordered ids.

### CLI

```bash
# Synthetic smoke fixture (default): temp storage, fake providers.
# Exercises the harness only — NOT evidence of real quality.
uv run python -m ragbot.evaluate --output artifacts/smoke-report.json

# Configured database, lexical leg only (dense unavailable-fake).
# Read-only; requires explicit opt-in:
uv run python -m ragbot.evaluate --mode sqlite --allow-live \
  --dataset eval/my-dataset.json --output artifacts/report.json

# Real embedded bundle + Qdrant, read-only (explicit opt-in required):
uv run python -m ragbot.evaluate --mode live --allow-live \
  --dataset eval/my-dataset.json --output artifacts/report.json

# Run + compare against a previous report (never overwrites it):
uv run python -m ragbot.evaluate --mode live --allow-live \
  --dataset eval/my-dataset.json --output artifacts/report.json \
  --baseline artifacts/baseline.json \
  --comparison-output artifacts/comparison.json \
  --threshold chunk_recall@6=0.05

# Compare two existing reports (no retrieval executed):
uv run python -m ragbot.evaluate compare --baseline old.json \
  --current new.json --output comparison.json
```

Exit codes: `0` success; `1` operational failure (for `run`, also
when any/all queries failed — the report is still written whenever
execution happened); `2` usage errors. A comparison is
**incomparable** when dataset name/revision/hash, retrieval
config, or index identity differ; deltas are still printed for
inspection but must not be read as improvement. Per-query
improved/regressed and newly-failed lists are always reported.

Reports record: schema version, dataset identity + content hash,
retrieval config, embedding provider/model, active index identity
(when available), app git commit (when detectable), timestamp,
execution mode, environment verification (`verified` only when a
live probe actually succeeded), aggregates, per-query results, and
errors. Absolute paths, secrets, and corpora are never included
(error details are bounded and scrubbed). Write default artifacts
to the ignored `artifacts/` directory; only the smoke dataset and
its curated baseline are committed (under `eval/`).

### Smoke fixture (committed)

`eval/smoke-dataset.json` + `eval/baseline-smoke.json` are the
deterministic synthetic fixture (four tiny documents, fake
providers, temp storage). Regenerate after intentional fixture
changes:

```bash
uv run python -m ragbot.evaluate --output eval/baseline-smoke.json \
  --emit-dataset eval/smoke-dataset.json
```

Tests pin both files against fresh builds, so fixture drift fails
loudly instead of silently changing expectations.

### Building a manually labelled real-paper dataset

1. Freeze the corpus: note the active index version; export chunk
   ids from SQLite (`chunks` table, `ordinal` order per document).
2. Write questions a researcher would ask; record `category`
   (recommended: `single-paper-lookup`, `section-spanning`,
   `lexically-distinctive`, `semantic`, `multi-paper-coverage`,
   `conflicting-evidence`, `unanswerable`, later
   `citation-support`).
3. Label by **reading the chunks** (open the passage, confirm it
   answers the query); never derive gold from generated answers.
   Use `acceptable_chunk_ids` only for genuine substitutes.
4. Keep scope `null` unless testing scoping; for unanswerable
   probes use `labelled: false` diagnostics (excluded from scores)
   or gold-free categories only if deliberately scored later.
5. Bump `revision` for any label change; the content hash in every
   report makes stale baselines incomparable automatically.
6. Baseline first (`--mode live` on your machine), then iterate.

### Safety guarantees

Evaluation is read-only with respect to production state: it never
calls the generation model, creates chats or generation requests,
writes to Qdrant, activates/rebuilds indexes, or modifies
documents/chunks/FTS5/manifests/settings. `sqlite`/`live` modes
require `--allow-live` and refuse to create a missing database.
In this sandbox no Ollama/Qdrant servers were reachable: fakes-mode
results are verified, closed-port `live` honesty is verified, and
real-server retrieval quality remains **unverified** (integration
skips are not verification).

## Optional reranking (Phase 5B)

When enabled, retrieval gains one bounded stage — everything before
and after it is unchanged Phase 4A behaviour:

```
dense + lexical legs → RRF fusion → SQLite scope/readiness
revalidation → top-N (RAG_RERANK_CANDIDATES) → local cross-encoder
scores → deterministic reorder (-score, RRF order, chunk_id)
→ tail keeps RRF order → parent-aware evidence (unchanged)
```

Semantics and safety:

- **Off by default.** `RAG_RERANKER_ENABLED=false` is the default:
  searches are byte-identical to Phase 4A/5A behaviour and the
  reranker is never called. (The pre-5B flag default was inert;
  making it live-by-default would have degraded every search on
  machines without the model.)
- **Local + conservative CPU.** Scoring is synchronous, chunked by
  `RAG_RERANK_BATCH_SIZE`, over at most `RAG_RERANK_CANDIDATES`
  child-chunk texts per search. No GPU code paths.
- **Explicit RRF fallback.** Any failure — provider not wired,
  runtime unavailable, provider exception, malformed/non-finite
  scores — keeps the exact RRF order, sets `degraded=true`, and
  records `rerank_error` (bounded). Reranking can reorder but can
  never broaden scope, resurrect stale chunks, or break search.
- **Diagnostics everywhere.** Search responses and evaluation
  reports carry `rerank_applied`, `rerank_candidates`,
  `rerank_error`, per-evidence `rerank_score` (null when not
  applied), and a `rerank` timing entry. Readiness gains a
  `reranking` capability (`not_configured` / `ready` /
  `unavailable`) that never gates overall readiness.
- **Strictly offline local model (hardening).** Enabling
  reranking never fetches anything. The provider loads *only* from
  the explicit local directory in `RAG_RERANKER_MODEL_PATH`
  (validated to contain `config.json`, weights, and tokenizer
  files); `RAG_RERANKER_MODEL` is identity/metadata and is never
  handed to a loader, so a bare model name cannot trigger a hub
  lookup. Loader calls pass `trust_remote_code=False` (and
  `local_files_only=True` when supported), mutate no global
  environment, and load lazily on first scoring use. A load
  failure is latched — later calls fail fast instead of retrying
  per query (restart the process after fixing local artifacts).

A/B evaluation (Phase 5A harness): run the same dataset with
reranking off and on, then compare. Identical configs are labelled
`comparison_kind: "reproducibility"`; same-dataset runs with
different reranker settings are labelled
`comparison_kind: "configuration_ab"` (verdict still
`incomparable` — the diff is printed prominently) with per-metric
deltas and per-query improved/regressed lists for inspection; read
the deltas as an A/B result, not a reproducibility verdict.

Enabling real reranking is a manual, offline operator setup:

```bash
# 1. Optional heavy runtime (NOT part of the normal install; the
#    backend and tests run without it):
uv sync --extra rerank            # or: pip install ".[rerank]"

# 2. Manually download a model snapshot OUTSIDE the application,
#    e.g.:  huggingface-cli download BAAI/bge-reranker-v2-m3 \
#             --local-dir /path/to/local-model
#    (any equivalent manual copy works; the app never downloads)

# 3. Point the backend at the local directory and enable:
RAG_RERANKER_ENABLED=true
RAG_RERANKER_MODEL_PATH=/path/to/local-model
```

CPU bounds (defaults): at most `RAG_RERANK_CANDIDATES=12`
candidates scored per search, in batches of
`RAG_RERANK_BATCH_SIZE=4`, with at most `RAG_RERANK_CONCURRENCY=1`
model invocation in flight (1..4). Scoring is synchronous local
CPU inference; empty/single-candidate candidate sets never invoke
the model. Input length is bounded before inference with the
model's own tokenizer/`max_length` when available (otherwise a
deterministic 4096-character cap) — word-token estimates are not
tokenizer counts. A real-model smoke check (skips cleanly without
the runtime or local directory):

```bash
RAG_RERANKER_MODEL_PATH=/path/to/local-model \
  uv run pytest -q tests/integration/test_reranking_integration.py
```

```bash
# Baseline (reranking off — the default):
uv run python -m ragbot.evaluate --mode live --allow-live \
  --dataset eval/my-dataset.json --output artifacts/baseline.json

# A/B run (reranking on) + comparison:
RAG_RERANKER_ENABLED=true uv run python -m ragbot.evaluate --mode live --allow-live \
  --dataset eval/my-dataset.json --output artifacts/reranked.json
uv run python -m ragbot.evaluate compare --baseline artifacts/baseline.json \
  --current artifacts/reranked.json --output artifacts/ab.json

# Sandbox-safe A/B without any services (deterministic FAKE reranker;
# mechanics/diagnostics only, not quality evidence):
uv run python -m ragbot.evaluate --output artifacts/ab-off.json
uv run python -m ragbot.evaluate --rerank --output artifacts/ab-on.json
```

Limitations: the real local cross-encoder path is **unverified**
in the sandbox (no `sentence-transformers`, no model, no
downloads); unit tests use a mocked runtime (asserting loader
kwargs, offline behaviour, latch, truncation, concurrency) plus
scripted fakes, and the integration test above self-skips without
prerequisites — a skip is not verification, and no real BGE
quality is claimed from any synthetic result. Reranking scores
child-chunk text only; parent expansion still happens afterwards
in evidence construction, unchanged.

## Tests and checks

## Multi-paper evidence collection (Phase 6A)

`POST /api/v1/reasoning/evidence` collects a bounded, labelled
evidence bundle across an **explicitly selected** paper set. It is
read-only and generates nothing: no LLM calls, no chats, no
generation requests. Multi-paper answer synthesis is a later phase
(6B+); 6A deliberately stops at structured evidence.

```bash
curl -X POST localhost:8000/api/v1/reasoning/evidence \
  -H 'Content-Type: application/json' \
  -d '{
        "query": "How does context length affect recall?",
        "document_ids": ["<paper-id-1>", "<paper-id-2>"],
        "subquestions": ["context length", "recall degradation"],
        "per_paper_limit": 4
      }'
```

- **Explicit selection only.** `document_ids` is required, ordered,
  and never empty (2–12 papers; caller order is the canonical
  order). There is no whole-library mode — an empty selection is a
  validation error, and duplicates are rejected. Unknown fields
  (model/candidate/collection overrides) are rejected; no
generation model is loaded for evidence collection.
- **Facets without rewriting.** Optional `subquestions` (max 3,
  distinct after normalization) are used verbatim; when absent the
  original `query` is the single facet. At most 36 paper × facet
  tasks run per request.
- **Prevalidation before retrieval.** Every paper must exist, be
  `ready`, match the active index version, and have retrievable
  child chunks in it — checked against authoritative SQLite.
  Failures return `422 invalid_selection` with bounded per-paper
  statuses (`ok`/`not_found`/`not_ready`/`stale_index`/
  `no_chunks`) and no retrieval runs; no active index returns
  `503 index_unavailable`. Nothing is silently omitted or mutated.
- **Sequential scoped fan-out.** The existing hybrid
  `RetrievalService` runs once per (paper, facet) with that single
  paper as scope (dense+lexical+RRF, configured reranker unchanged,
  CPU-only, concurrency 1). Hits are revalidated against SQLite;
  per-paper results are deduplicated by `chunk_id` keeping all
  facet associations. Evidence is never merged across papers.
- **Fair round-robin budgeting.** Depth 0 allocates each paper's
  best remaining block in canonical order, then depth 1, etc.,
  within the per-paper (default 4) and total (default 36) limits.
  Scores from separately scoped searches are never compared across
  papers. Candidates that do not fit are listed in `deferred`
  (`chunk_id`, `document_id`, `facet_indices`, `reason:
  "not_allocated"`) and the bundle is marked `truncated` — deferred
  evidence stays visible for a later synthesis stage instead of
  being dropped silently.
- **Bundle labels.** `E1…En` are assigned only after allocation
  (canonical paper order, then allocated order), are deterministic
  across identical requests, and map explicitly to
  `chunk_id → document_id`. They are response-scoped only — never
  persisted and not chat citations.
- **Coverage semantics.** Per facet and per paper:
  `evidence_found`, `no_evidence` ("none retrieved by this
  configuration", never "the paper lacks the answer"),
  `retrieval_error`, and `budget_deferred` (paper had candidates
  but the budget allocated none). Retrieval errors are **never**
  reported as `no_evidence`: facet infrastructure failures fail the
  whole request (`409 rebuild_required` / `503 index_unavailable`
  / `503 retrieval_unavailable`) with bounded per-paper errors, so
  a returned bundle always has `summary.complete: true`;
  `truncated` separately flags budget deferral. Degradation and
  reranker fallback (RRF order kept) are preserved alongside
  evidence and counted distinctly. An eligible-but-empty collection
  returns a complete empty matrix with every paper `no_evidence`.
  The bundle never claims to contain all relevant evidence.

Verification status: unit tests use fake providers, a scripted
retrieval stub, and temporary SQLite (including a real-service
pass with fake embedder/vector index and a three-paper synthetic
fixture that exercises machinery only — no retrieval-quality
claims). No live Ollama/Qdrant/reranker run was performed for 6A;
skipped integration tests remain unverified, not verification.

## Multi-paper answer synthesis (Phase 6B)

`POST /api/v1/reasoning/answer` answers a question across an
explicitly selected paper set by synthesising over one Phase 6A
evidence bundle. **Multi-paper mode is triggered only by explicit
`document_ids` selection** (2–12 papers, 6A bounds) — there is no
separate planner/classifier LLM call and no query rewriting, which
keeps the flow deterministic and CPU-friendly: the only model
calls are bounded note extraction and one synthesis.

```bash
curl -N -X POST localhost:8000/api/v1/reasoning/answer \
  -H 'Content-Type: application/json' \
  -d '{
        "chat_id": "<chat-id>",
        "query": "How do these papers disagree on calibration?",
        "document_ids": ["<paper-id-1>", "<paper-id-2>"],
        "subquestions": ["calibration method", "reported disagreement"],
        "client_request_id": "<uuid>"
      }'
```

SSE sequence (exactly one terminal event):

```
status    {stage: evidence_collecting}
evidence  {mappings: [{label, chunk_id, document_id, ...}], coverage: {...}}
status    {stage: notes_extracting, batch: i, total_batches: n}  (per batch)
status    {stage: synthesizing}
token     {text}                       (final answer only)
done      {..., citations, invalid_labels, warnings, coverage,
           rounds_used, deferred_unprocessed, context_truncated?}
```
`cancelled` / `error` are the other terminal events. Cancellation
uses the existing `POST /api/v1/chats/{id}/cancel` endpoint (the
same registry serves both modes). Idempotency follows Phase 4B:
same `client_request_id` + identical payload replays the terminal
outcome with no new model calls; different payload → `409
client_request_id_conflict`; still running → `409
request_in_progress`. Missing generation artifacts return `409
generation_not_configured` (`MODEL_ARTIFACT_BLOCKED`) before
anything is persisted; search
and ingestion are unaffected. Generation concurrency shares the
existing bounded slots with single-paper chat.

- **One 6A collection per request.** If collection fails
  (incomplete matrix), the request is persisted `failed` and a
  terminal SSE `error` is emitted — synthesis never runs on a
  partial matrix. If no paper retrieved evidence, the persisted
  answer is exactly `Insufficient evidence in the selected
  papers.` with zero model calls.
- **Batched note extraction.** Papers with allocated evidence are
  grouped (≤4 per call by default); each call returns strict
  per-paper notes (`PAPER doc_<id>` blocks with
  method/dataset/findings/limitations/evidence/missing) parsed
  deterministically — malformed output, unknown labels, or
  output-limit truncation fail the request (`notes_malformed` /
  `notes_truncated`) rather than being repaired or silently
  shortened. Papers with no evidence never reach the model: the
  backend adds a deterministic `no_evidence` note so every
  selected paper is represented. Note output is never streamed
  and never persisted as an answer.
- **Deferred evidence.** 6A-deferred chunks are loaded from
  SQLite by id (no re-retrieval) and processed in bounded extra
  rounds (default: 2 rounds × 4 chunks/paper), merged into the
  notes deterministically. Anything left unprocessed is counted
  (`deferred_unprocessed`) and warned about in `done` — coverage
  is never claimed complete while deferrals remain.
- **Synthesis + budgeting.** One final prompt carries the query,
  facets, all papers' notes, and admitted evidence blocks under
  the configured context cap (approximate word tokens, as in 4B):
  note-cited blocks first, then label order; omissions are
  recorded (`context_omitted_labels`, warning), never silent.
  The model must compare agreements/disagreements/methods/
  datasets/limitations, report missing information per paper,
  and cite only supplied labels.
- **Citations.** Only bundle `[E#]` labels validate (`E1` ≠
  `E10`); unknown labels are reported bounded and never linked.
  Valid citations persist with SQLite page snapshots. Validation
  proves label→chunk mapping, not semantic support.
- **Persistence.** Schema v5 stores `mode`, the bundle
  `matrix_hash`, resolved subquestions, `rounds_used`, and the
  coverage summary on the generation-request row; user message
  first, assistant message + citations at the terminal boundary,
  states `completed|cancelled|failed|interrupted` (startup
  reconciliation covers orphaned multi-paper rows). Coverage in
  the `evidence`/`done` events and stored JSON distinguishes
  `evidence_found` / `no_evidence` / `budget_deferred` per paper
  plus degraded-retrieval and reranker-fallback counts.

Verification status: unit tests use fake generation providers
(prompt-dispatching scripted model) with the real 6A service over
fake embedder/vector index, plus scripted bundles for deferred/
truncation/cancellation edge cases. A guarded live integration
test self-skips without a verified bundle/Qdrant; **no live multi-paper verification has been
performed yet** (nothing was downloaded or pulled).

Tests use temporary directories/databases and fake providers (the
embedded runtime is exercised against a fake sidecar subprocess);
no bundle artifacts/Qdrant/GPU is required. Real-server checks are
`integration`-marked and self-skip when unreachable — a skip is
**not** verification; only a passing run against your real services
verifies real embedded-embedding/Qdrant behaviour (nothing is downloaded; the
Qdrant test creates and cleans up only its own random-named
collection/alias).

```bash
cd backend
uv run pytest -q                 # unit tests (incl. API/storage/indexing/retrieval fakes; real temp-SQLite FTS5); integration skips without servers
uv run pytest -q -m integration  # opt-in: verified-bundle embedded generation/embeddings, Qdrant round-trip/search, end-to-end retrieval + generation (skips with MODEL_ARTIFACT_BLOCKED/EMBEDDING_ARTIFACT_BLOCKED without artifacts)
uv run ruff check .
uv run ruff format --check .
uv run mypy ragbot
```

Equivalent without uv: replace `uv run` with the venv's interpreter,
e.g. `.venv/bin/python -m pytest -q` from the repository root venv.

## Runtime telemetry, inspection & cooperative scheduling (Phase 7A)

Phase 7A adds the measurement and scheduling foundation for later
adaptive offloading (Phase 7B). It is **CPU-first**: the backend and
all workflows run with no GPU, no GPU tools, and no optional
packages. It changes no model placement or loading, selects no GPU
layer counts, and claims no acceleration — `RAG_EXECUTION_MODE` and
the `RAG_OFFLOAD_*` settings remain inert metadata, and diagnostics
report `offload.status = "not_implemented"`, `control =
"unmanaged"`.

### Telemetry (`ragbot/runtime/telemetry.py`)

On-demand, throttled snapshots (default every 5 s, bounded in-memory
history of 120; no telemetry SQLite table): monotonic + wall
timestamps, logical CPU count, CPU utilization, load average,
total/available memory, process RSS — plus an optional GPU block.
**Unknown is not zero**: CPU% is `null` until a second sample
exists, and any field the platform cannot supply is `null`, never a
fabricated 0. Telemetry failure degrades to the last good snapshot
(or `null`) with a `collection_failures` counter; it can never fail
startup or a core path.

GPU inspection is **opt-in** (`RAG_RUNTIME_GPU_INSPECTION_ENABLED`)
and runs `nvidia-smi` with a fixed argv, no shell, and a 2 s bound.
Missing tool → `unknown`; failure/timeout/malformed output →
`unavailable`; empty success → `not_detected`; otherwise
`available` with only the tool-reported name/VRAM. Detection alone
implies nothing about speed, layers, or placement.

### Embedded generation runtime inspection

`GET /api/v1/runtime` reports the embedded llama.cpp supervisor's
bounded diagnostics under `generation_runtime`: lifecycle state
(`stopped|starting|ready|unloading|failed`), whether the model is
resident, idle-unload configuration/counters (starts, cold wakes,
idle unloads), active leases, last-used/startup timings, requested
CPU settings with `requested_gpu_layers`, and bounded errors.
Inspection is strictly read-only — probing never launches the
sidecar. Observed GPU placement stays `unknown` unless genuinely
verified; there is no `/api/ps`-style external inspection and no
layer-split claim is ever derived from process metadata.
Autonomous offload remains `not_implemented`.

### Metrics

Process-local, bounded, content-free aggregates (numbers/enums
only — query/prompt/answer text cannot enter by construction):
retrieval (total/dense/lexical), reranker latency + fallback count,
evidence collection, notes extraction (separate from synthesis),
generation TTFT/total/fragment estimates (provider `eval_count`
only when actually supplied), embedding-batch latency,
completed/cancelled/failed/interrupted outcomes, and background
deferral episodes/seconds. No metrics database or external service.

### Interactive lease & worker backpressure

Foreground generation acquires a durable SQLite lease (schema v6,
`runtime_interactive_leases`) after validation/slot acquisition and
before expensive model work, heartbeats it inline while streaming
(no thread per token), and releases it on every terminal path —
completed, cancelled, failed, interrupted, disconnect, and
prepare-time failure. Leases expire after the TTL (default 30 s,
heartbeat 10 s), so a crashed API process cannot pause background
work forever; expiry/reaping is transactional across connections
and processes. The 4B generation-request idempotency remains the
only request state machine — leases are transient coordination
only. If lease acquisition fails, generation proceeds lease-less
with a `coordination_failures` metric (degraded, never
half-created); if lease state is unreadable, the gate conservatively
defers.

The indexing worker checks the gate **before each new embedding
batch**: while a lease is active it waits (polling, heartbeating
its job lease so the job cannot be stolen; durable state stays
`embedding`), an already-started batch always finishes, and work
auto-resumes on release/expiry. Parsing/chunking are untouched, and
only generation triggers backpressure. Deferral episodes/seconds
are metered.

### Diagnostics endpoint

```bash
curl localhost:8000/api/v1/runtime
```

Returns bounded `execution_mode` metadata, `coordination_status`,
`background_deferred`, active generation/lease counts,
`generation_slots`, the metrics aggregates, the latest telemetry
snapshot (`null` fields = unknown/unavailable), embedded
generation-runtime lifecycle state, and the offload block above. No paths,
environment values, secrets, or content; no model loads; not a
prerequisite for liveness/readiness. Autonomous transitions are
not implemented; manual verified profiles apply at idle
request-boundary transitions only (Phase 7B).

### Known 6B limitation (documented, pre-release fix required)

Deferred-evidence chunks processed into notes may sit outside the
final bundle citation map; claims derived solely from such
deferred-only notes must not be presented as evidence-backed cited
claims. 7A documents this (see `specs/phase-7a-*/spec.md` §10) and
does not redesign synthesis.

Verification status: unit tests cover telemetry/GPU failure modes,
lease semantics across two connections, generation lease lifecycles
on all terminal paths, gate defer/resume, and the runtime endpoint
with fake providers only. The two-process smoke is opt-in
(`RAGBOT_TWO_PROCESS_SMOKE=1`) and passed when run; guarded live
embedded-bundle integration tests self-skip without verified
artifacts. **Live GPU inspection behavior remains unverified.**

## Manual offload profiles & benchmarks (Phase 7B)

Phase 7B adds the verified profile catalog for later adaptive
offloading. It is **manual and operator-driven only**: no
autonomous profile selection, no continuous layer adjustment, no
live migration during generation, no profile change mid-generation
(launch changes restart the owned sidecar at the idle barrier), and
no acceleration claim from device detection. Autonomous adaptation
remains a later phase (7C).

### Provider capabilities — what the embedded llama.cpp adapter can honestly do

`ragbot/runtime/capabilities.py` defines the contract (placement
management, explicit generation-option support, GPU-layer request
support, explicit layer control, placement inspection, apply
boundary, model reload, catalog verification, layer-count
metadata). For the embedded adapter (`LlamaCppAdapter`,
`provider_id="embedded_llamacpp"`) the honest stance is:
placement is **explicit** via launch options owned by the
supervisor; deterministic layer counts are supported at the
**restart boundary** (`explicit_layer_control="supported"`,
`apply_boundary="restart"`) — never mid-generation; GPU-layer
requests are expressible but the CPU-safe default profile requests
`0`; placement inspection is unavailable, so observed placement
stays `unknown` unless genuinely verified. Profiles the adapter
can represent are `provider_default`, `cpu_requested`, and
`explicit_gpu_layers` with allowlisted options (`num_ctx`,
`num_predict`, `temperature`, `batch_size`, `micro_batch_size`,
`n_gpu_layers`, `mmap`); `provider_managed_gpu` requests are
rejected. Historical Ollama profiles/benchmarks are preserved but
stale/ineligible after migration v8 and can never be applied.

### Profiles, identity, and verification states

Profiles (`offload_profiles`, schema v7) are identified by a hash
of provider + exact model + runtime version + kind + allowlisted
options + context/generation config + hardware fingerprint.
Changing the LLM, runtime, context, options, or hardware produces
a different (stale) profile — results never carry over silently.
States: `unverified → verified | not_beneficial | rejected`, plus
`stale` on identity mismatch. *Verified* means a real opt-in
benchmark executed successfully with a compatible fingerprint —
it does not mean faster. Benchmark runs are retention-bounded
(10/profile). Startup never loads a model, runs a benchmark, or
restores an unverified/experimental profile; only a verified,
compatible profile's (in-memory) options are restored.

### Benchmarking (explicit opt-in only)

```bash
python -m ragbot.offload_admin capabilities   # read-only
python -m ragbot.offload_admin profiles        # read-only
python -m ragbot.offload_admin status          # read-only
python -m ragbot.offload_admin benchmark --profile default \
    --allow-model-inference
python -m ragbot.offload_admin activate --profile <id>
```

Benchmarking requires `--allow-model-inference`, the exact
verified runtime bundle (artifacts are never downloaded), a fixed
synthetic prompt (never user content), a bounded wait for
foreground idleness coordinated through the 7A interactive lease,
and it never activates the profile. Metrics per run: warmup vs
measured accounting, TTFT, total duration, provider
load/prompt-eval/eval durations and counts when supplied,
provider-derived tokens/second only from provider metadata
(fragment rates are labelled estimates and never qualify
throughput), memory available before/after when available, and
bounded failure reasons (including OOM-like provider failures).
Outcomes: `verified`, `not_beneficial` (improvement over the
active verified baseline below `RAG_OFFLOAD_MIN_IMPROVEMENT`),
`rejected`, `stale`. Failures preserve the previous active profile.

### Manual activation and the idle-transition barrier

`activate` records operator intent (unverified profiles require
`--experimental` and are marked experimental; stale profiles are
refused). The API applies the profile atomically at the next idle
request boundary: new admissions are gated while active
generations drain (bounded by
`RAG_PROFILE_TRANSITION_WAIT_SECONDS`), background work is deferred
via the coordination lease, generation options apply per request
(launch changes restart the sidecar), and
failure restores the previous profile with a latched, bounded
error. Requests arriving mid-transition wait boundedly, then
receive `409 runtime_transitioning`. Options never change
mid-stream; a request always finishes under its starting profile.
The supervisor owns the single sidecar process — nothing external
can be serving the model. Documents/chunks/indexes/chats are never
modified by transitions.

### Diagnostics

`GET /api/v1/runtime` `offload` block: provider capabilities,
`explicit_layer_control`, active profile (id/kind/state/
experimental), requested options, observed placement (unknown
unless verified), compatible verified-profile count, last benchmark,
transition state + last error, and
`autonomous_controller: "not_implemented"`. No arbitrary option
submission, load/unload controls, shell, paths, or secrets.

Verification status: unit tests use fake adapters/providers and
temp databases (38 new tests; fake benchmarks structurally cannot
create verified claims). Guarded live tests (capability
inspection, CPU benchmark under `RAGBOT_LIVE_BENCHMARK=1`, NVIDIA
under `RAGBOT_NVIDIA_BENCHMARK=1`, AMD under
`RAGBOT_AMD_BENCHMARK=1`) self-skip without prerequisites.
**Live CPU/NVIDIA/AMD behavior remains unverified.** The Phase 6B
deferred-evidence citation limitation remains documented and open.

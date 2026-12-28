# Tasks: Phase 1 Backend Foundation and SQLite Storage

## Implementation

- [x] Backend package + `backend/pyproject.toml` (FastAPI/uvicorn runtime, pinned dev tools, `uv.lock` generated; legacy `requirements.txt` untouched).
- [x] Typed settings with `RAG_*` env vars, `backend/.env.example`, app-data/database/files/runtime directories, loopback default, no invented Qwen tag, unsafe/contradictory-layout validation.
- [x] FastAPI composition root with lifespan resource management, JSON logging, request IDs, consistent error envelope.
- [x] `GET /api/v1/health` (liveness) and `GET /api/v1/health/ready` (sqlite readiness; ollama/qdrant explicitly `not_initialized`).
- [x] SQLite: FK on, WAL, busy timeout, explicit transactions.
- [x] Versioned migrations + initial schema (documents, paper_metadata, parent_sections, chunks, chats, messages, message_citations, ingestion_jobs, index_manifests, settings); no embeddings stored.
- [x] Focused repositories (documents incl. atomic bundle + paper metadata, jobs, chats/citations, index manifests, settings) keeping SQL out of routes.
- [x] Document/ingestion-job state machines with validated, tested transitions; documents always start `queued`.

## Tests

- [x] Config loading, invalid/contradictory configuration, storage-path derivation.
- [x] Migrations from empty DB, repeated execution, data preservation, failed-migration rollback.
- [x] Foreign keys, uniqueness constraints, repository transaction rollback/atomic bundle.
- [x] Valid/invalid document and job transitions (incl. queued→ready rejection).
- [x] Health/readiness with unavailable externals; readiness before vs after lifespan.
- [x] Startup/shutdown (lifespan twice) with no Ollama/Qdrant/GPU; earlier extraction tests retained.

## Documentation

- [x] `backend/README.md`: setup, run, test/lint/type commands, storage/migration approach, explicit non-goals.
- [x] Root `README.md`: minimal Phase 1 status line.
- [x] This specification/plan/tasks updated to the Phase 1 definition.

## Verification

- [x] `pytest -q` in `backend/` — passing (see Phase 1 report for exact counts).
- [x] `ruff check .` / `ruff format --check .` in `backend/` — clean.
- [x] `mypy ragbot` in `backend/` — clean.
- [x] Real uvicorn startup smoke against a temporary app-data directory.

## Explicitly deferred (later roadmap phases)

- [ ] Document parsing/chunking execution, durable ingestion worker (Phase 2 execution).
- [ ] Qdrant indexing, versioned collections, FTS5/hybrid retrieval, reranking (Phases 3/6).
- [ ] Document/chat APIs, SSE streaming, generation (Phase 4+).
- [ ] React/Tauri UI (Phase 7), multi-paper reasoning (Phase 8), GPU controller (Phases 9–10).

# Implementation Plan: Phase 1 Backend Foundation and SQLite Storage

## Summary

Extend the extracted `backend/ragbot` package (config, document models,
Ollama provider) with: storage-directory settings; `storage/` package
(database connections, append-only migrations, records, state machines,
focused repositories for documents/jobs/chats/catalog); and a FastAPI
composition root (`main.py`) whose lifespan initializes SQLite, with
`api/health.py` liveness/readiness, JSON logging, request IDs, and a
consistent error envelope. Dependencies: FastAPI + uvicorn (runtime),
httpx/pytest/ruff/mypy (dev), locked via `backend/uv.lock` (`uv lock`).

## Technical Context

- Runtime: Python 3.11; SQL via stdlib `sqlite3` (no ORM framework).
- Tooling: uv for environment/lock (`uv sync --extra dev`,
  `uv lock`), pytest/Ruff/mypy configured in `backend/pyproject.toml`.
- Data: `<app_data>/ragbot.sqlite3` (+ WAL siblings), `files/`,
  `runtime/` under the configurable application-data root.

## Steps

1. Extend settings: app-data/database/files/runtime paths with
   derived defaults and contradictory-layout validation; loopback-only
   bind validation; log level.
2. Add migrations (schema v1: documents, paper_metadata,
   parent_sections, chunks, chats, messages, message_citations,
   ingestion_jobs, index_manifests, settings) applied transactionally
   and recorded in `schema_migrations`.
3. Add repositories + records + document/job state machines with
   validated transitions and atomic bundle inserts.
4. Add FastAPI factory + lifespan + health/readiness + error envelope
   + structured logging; module-level `app` for uvicorn.
5. Tests in temporary directories: config, migrations (empty +
   repeated + rollback), FK/uniqueness/transactions, state machines,
   health/readiness with unavailable externals, startup/shutdown.
6. Document setup/commands/storage approach in `backend/README.md`;
   minimal status line in root `README.md`.

## Validation

- `cd backend && uv run pytest -q` (or venv equivalent)
- `cd backend && uv run ruff check .`
- `cd backend && uv run ruff format --check .`
- `cd backend && uv run mypy ragbot`
- Manual uvicorn smoke: health + ready against a temp app-data dir.

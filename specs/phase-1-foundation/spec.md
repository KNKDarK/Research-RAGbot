# Feature Specification: Phase 1 Backend Foundation and SQLite Storage

## Overview

Phase 1 builds the target backend foundation without touching the legacy
Streamlit/ChromaDB application: typed configuration, an authoritative
SQLite store (versioned migrations, repositories, state machines), and
a FastAPI composition root with health/readiness, structured logging,
and a consistent error envelope. Earlier extraction work (configuration,
document models, Ollama provider access) is retained and extended.
Document parsing, embeddings, Qdrant, generation, UI, and GPU
adaptation are later phases.

Note: `docs/implementation/phase-0-audit.md` referenced by the Phase 1
task is not present in this repository; this specification is derived
from `README.md` and repository inspection instead (recorded as a
deviation in the Phase 1 report).

## Acceptance Criteria

- Given no Ollama/Qdrant/GPU is running, when the backend starts, then
  it serves `/api/v1/health` and initializes SQLite via migrations;
  `/api/v1/health/ready` is `200` with sqlite `ready` at the current
  schema version, and ollama/qdrant explicitly `not_initialized`.
- Given the app exists but its lifespan has not run, when readiness is
  checked, then it returns `503` with sqlite `not_initialized`
  (readiness never claims uninitialized dependencies are ready).
- Given an empty database path, when migrations run (once or repeatedly),
  then the full Phase 1 schema exists at version 1 and existing rows
  survive re-migration.
- Given duplicate content hashes, bad foreign keys, duplicate ordinals,
  or a second active job/manifest, when writes are attempted, then the
  database rejects them.
- Given a new document row, when its status is examined, then it is
  `queued` — `ready` is reachable only through the validated pipeline
  transitions, and failures require an error message.
- Given invalid configuration (placeholder model tag, all-interface
  bind, bad storage layout, out-of-range values), when settings load,
  then a clear `ConfigurationError` is raised and nothing is created.
- Given any API error, when the response is returned, then it uses the
  `{error: {code, message, details}}` envelope.

## Requirements

- SQLite: WAL, foreign keys on, busy timeout, explicit transactions,
  append-only versioned migrations, no embeddings stored.
- SQL/transactions live in repositories, never in route functions.
- Legacy app, uploads, and any local ChromaDB backup untouched.

## Out of Scope

- Parsing (PyMuPDF/Docling/OCR), chunking execution, embeddings,
  Qdrant/FTS5 retrieval, reranking, generation endpoints, worker.
- React/Tauri UI, multi-paper reasoning, GPU offload controller.
- Wiring the Ollama provider into the app (remains unit-tested only,
  `integration`-marked live test skipped without a server).

# Tasks: Phase 1 Backend Foundation Extraction

## Implementation

- [x] Extract configuration into `backend/ragbot/config.py` (no invented/default Qwen tag; placeholder rejection; loopback defaults).
- [x] Extract document models into `backend/ragbot/documents.py` (1-based pages, legacy origin/page conversion, SHA-256 + basename validation).
- [x] Extract Ollama access into `backend/ragbot/providers/ollama.py` behind `providers/base.py` protocols (stdlib HTTP, injectable transport, exact-tag catalog).
- [x] Add `backend/pyproject.toml` and `backend/.env.example`.
- [x] Preserve legacy `app.py`/`engine.py`/`requirements.txt` and user data untouched.

## Tests

- [x] Unit tests for configuration defaults, env parsing, validation, and no-env-mutation import guard.
- [x] Unit tests for document-model validation and legacy conversions.
- [x] Unit tests for Ollama provider with a fake transport (health, catalog exactness, embed, generate, retry).
- [x] Integration-marked live-Ollama test that skips when no server is reachable and never downloads models.

## Documentation

- [x] Add Phase 1 specification, plan, and task tracking under `specs/phase-1-foundation/`.

## Verification

- [x] `cd backend && python -m pytest`
- [x] `cd backend && python -m ruff check .`
- [x] `cd backend && python -m ruff format --check .`
- [x] `cd backend && python -m mypy ragbot`

## Explicitly deferred (later roadmap phases)

- [ ] SQLite storage, migrations, durable jobs, content-addressed files (Phase 2).
- [ ] Qdrant indexing and versioned rebuilds (Phase 3).
- [ ] FastAPI endpoints and streaming chat (Phase 4).
- [ ] Hybrid retrieval/reranking (Phase 6), UI (Phase 7), multi-paper reasoning (Phase 8), GPU controller (Phases 9-10).

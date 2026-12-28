# Implementation Plan: Phase 1 Backend Foundation Extraction

## Summary

Create `backend/ragbot` (stdlib-only in this phase) containing the
extracted pieces of `engine.py`: `config.py` (settings + validation),
`documents.py` (typed document/chunk models), and
`providers/` (`base.py` protocols + `ollama.py` HTTP client with an
injectable transport). The legacy flat application is preserved
byte-for-byte until feature parity.

## Technical Context

- Runtime: Python 3.11 (backend target; local sandbox is 3.11.2).
- Runtime dependencies added: none for Phase 1 (no LangChain, no
  FastAPI, no model downloads).
- Dev checks mirror the repo conventions: pytest, Ruff, Mypy.
- External services: a locally running Ollama server is used only by
  the opt-in `integration`-marked test, which reads version/model
  metadata and skips when unreachable.

## Steps

1. Add `backend/pyproject.toml`, `backend/.env.example`, package
   skeleton with side-effect-free imports.
2. Implement `Settings.from_env` with documented defaults, placeholder
   rejection for `RAG_LLM_MODEL`, and range validation.
3. Implement document models with 1-based page ranges, SHA-256 and
   filename validation, and tested legacy conversions.
4. Implement `OllamaClient` (version/tags/embed/generate) behind
   provider protocols, with typed errors and injectable transport.
5. Add unit tests (fake transport) + skipped-by-default integration
   test; run pytest, Ruff check/format, and Mypy in `backend/`.

## Validation

- `cd backend && python -m pytest`
- `cd backend && python -m ruff check .`
- `cd backend && python -m ruff format --check .`
- `cd backend && python -m mypy ragbot`

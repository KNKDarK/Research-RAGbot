# Feature Specification: Phase 1 Backend Foundation Extraction

## Overview

Extract configuration, Ollama access, and document models from the legacy
Streamlit `engine.py` into the target `backend/ragbot` package, without
changing the legacy application. This is Roadmap Phase 1 in `README.md`;
storage (SQLite/Qdrant), FastAPI endpoints, UI, multi-paper reasoning,
and the GPU controller are later phases and are out of scope here.

## Acceptance Criteria

- Given no `RAG_LLM_MODEL` in the environment, when settings are built,
  then no generation model tag is invented or defaulted, and requesting
  one fails with guidance to use the exact tag from `ollama list`.
- Given a documentation placeholder (`replace_with_...`/`your_...`) as
  `RAG_LLM_MODEL`, when settings are built, then a configuration error
  is raised.
- Given legacy `OLLAMA_HOST` only, when settings are built, then it is
  honoured as the Ollama URL fallback; `RAG_OLLAMA_URL` takes precedence.
- Given legacy document metadata with a 0-based page index, when a
  document model is built, then the stored page is 1-based exactly once.
- Given chunk metadata that violates the README requirements (bad
  SHA-256, inverted page range, path in filename, empty text/IDs),
  when a chunk model is built, then validation rejects it.
- Given an unreachable Ollama server, when the provider health check
  runs, then it reports unavailable instead of raising; model
  availability requires an exact tag match.
- Given the backend package is imported, when the process environment
  is inspected, then no GPU override variables have been set.

## Requirements

- Provider-specific code stays behind `providers/base.py` protocols.
- Unit tests use a fake transport; live-server tests are marked
  `integration` and never download models.
- Legacy `app.py`, `engine.py`, `uploads/`, and any local `chroma_db/`
  backup are untouched.

## Out of Scope

- SQLite storage, migrations, durable jobs, content-addressed files.
- Qdrant indexing, FTS5, hybrid retrieval, reranking.
- FastAPI app, worker, SSE streaming, React/Tauri UI.
- Multi-paper reasoning and any GPU offload controller/benchmarks.

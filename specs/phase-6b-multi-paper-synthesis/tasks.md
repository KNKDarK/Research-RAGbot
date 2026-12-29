# Phase 6B tasks — multi-paper answer synthesis

- [x] Verify HEAD/worktree (`d91ca19`, clean); pre-change battery
      530 passed / 9 skipped (actuals).
- [x] Add spec / plan / tasks (`specs/phase-6b-multi-paper-synthesis/`).
- [x] Schema v5 migration + record/repository fields.
- [x] Shared slots/cancel injection; additive stream-event fields.
- [x] 6A `resolve_facets` extraction (behaviour-preserving).
- [x] `generation/multi_paper_prompts.py`: notes parser/builders,
      deferred merge, synthesis budgeting.
- [x] `generation/multi_paper.py`: prepare/stream orchestration.
- [x] `POST /api/v1/reasoning/answer` (SSE) + serializer; lifespan
      wiring with shared runtime.
- [x] Tests: 29 unit tests (happy path over real 6A service,
      batching, deferred rounds/warnings, malformed notes,
      citations incl. E10/E11, cancellation mid-notes/-synthesis,
      idempotent replay/conflict/in-progress, busy, missing-model,
      incomplete-matrix persistence, reconciliation, read-only
      documents/index, direct endpoints unchanged) + migration
      version assertions 4→5 in 4 files (intentional).
- [x] Guarded live integration test (self-skips without Ollama/
      Qdrant/models; no pulls).
- [x] Full battery + Ruff + format + Mypy green.
- [x] Docs: backend README 6B section + config rows, `.env.example`,
      root README status (API-level synthesis; live verification
      pending; legacy remains until UI parity).
- [x] Commit + push; update PR #2.

## Explicitly out of scope

- [ ] UI. GPU adaptation. Planner/classifier LLM. Query rewriting.
- [ ] Legacy migration. Retrieval/reranker changes.

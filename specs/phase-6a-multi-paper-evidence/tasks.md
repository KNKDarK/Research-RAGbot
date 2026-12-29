# Phase 6A tasks — bounded multi-paper evidence collection

- [x] Verify HEAD/worktree; run pre-change battery
      (498 passed, 9 skipped — actuals).
- [x] Add spec / plan / tasks (`specs/phase-6a-multi-paper-evidence/`).
- [x] Configuration: `multi_paper_*` settings + env + validation.
- [x] `ragbot/reasoning/evidence.py`: request/response contract,
      `EvidenceCollectionError`, `MultiPaperEvidenceService`
      (facet/selection resolution, prevalidation, sequential
      scoped fan-out, dedup, round-robin allocation, labelling).
- [x] `ragbot/api/reasoning.py`: `POST /api/v1/reasoning/evidence`.
- [x] `main.py`: lifespan wiring, error handler, router.
- [x] Tests: 32 unit tests incl. three-paper synthetic fixture
      (machinery only), real-service fake-backed end-to-end,
      read-only guarantees. No existing test changes.
- [x] Full battery + Ruff + format + Mypy green.
- [x] Docs: backend README Phase 6A section; root README status
      note (no multi-paper generation claim).
- [x] Commit + push; update PR #2.

## Explicitly out of scope (later phases)

- [ ] Answer synthesis / generation from evidence bundles (6B+).
- [ ] LLM query decomposition or rewriting.
- [ ] Chat/citation persistence of bundle labels.
- [ ] UI. GPU work. Parallel fan-out.

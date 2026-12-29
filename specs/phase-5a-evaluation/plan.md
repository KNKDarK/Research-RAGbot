# Phase 5A plan — retrieval evaluation harness

## Preflight

- Baseline at Phase 4B commit `e30c370`: battery green before
  changes (366 passed, 7 skipped; Ruff/format clean; Mypy clean
  41 files). Note: the sandbox checkout initially presented HEAD
  reset to the `main` base (`8edc3ae`) with carried-over files
  untracked and no venv; verified the remote branch tip intact,
  confirmed the stray copy was byte-identical to `e30c370`, reset
  local branch to it, rebuilt the venv, and re-ran the full
  pre-change battery green before modifying anything.
- Sandbox has no Ollama/Qdrant running → fakes for unit tests;
  live behaviour covered by opt-in integration tests and reported
  as unverified until run with services up.
- Inspected: retrieval service/evidence (sync `search`, rich
  diagnostics: candidate counts, leg errors, degraded, truncated,
  parent text_kind), ingestion worker + indexing worker +
  `ensure_active_index`, provider protocols, config fields,
  index_admin CLI conventions, tests' fake providers.

## Design decisions

- **Measure final evidence only.** Predictions = ordered final
  evidence chunk/document ids (deduped, rank-preserving). The
  service exposes candidate *counts* but not pre-evidence ordered
  ids, so candidate-pool recall reports `unavailable` rather than
  being estimated from final evidence.
- **Sync runner.** `RetrievalService.search` is synchronous;
  runner takes a sync `execute` adapter. `RetrievalError.code`
  becomes the failed-query code; unexpected exceptions are caught
  per query and recorded (never crash the run, never zero-score).
- **Modes.** `fakes` builds the smoke fixture in temp storage;
  `sqlite` runs the configured DB with deliberately-unavailable
  fake dense providers (lexical-only, degraded-but-honest);
  `live` wires real Ollama/Qdrant clients. Non-fakes modes need
  `--allow-live` and an existing DB file (refuse to create one).
- **Deterministic fixture ids** via temporary counter-based
  `uuid.uuid4` substitution inside the builder only, restored on
  exit — makes the committed smoke dataset/baseline byte-stable
  and pinnable by tests.
- **Comparison strictness.** Dataset hash/revision, full retrieval
  config, and index identity (version/collection/model/dimension)
  must all match to be `comparable`; volatile fields (timestamps,
  document counts, git commit) are excluded from identity.
- **No new dependencies** (stdlib + existing stack only).

## Implementation order

1. `ragbot/evaluation/dataset.py` — typed strict loader.
2. `ragbot/evaluation/metrics.py` — pure metric primitives +
   aggregation (nearest-rank percentiles).
3. `ragbot/evaluation/runner.py` — execution, report, comparison.
4. `ragbot/evaluation/smoke.py` — fixture + fake providers.
5. `ragbot/evaluate.py` — CLI (run/compare, modes, thresholds).
6. Tests (dataset/metrics/runner/compare/smoke/CLI/integration),
   committed `backend/eval/` artifacts, docs, `.gitignore`.

# Phase 5B plan — optional cross-encoder reranking

## Preflight

- Baseline at Phase 5A commit `2558ad8` (on `e30c370`): HEAD and
  clean tree verified in place; battery re-run green before
  changes (461 passed, 8 skipped; Ruff/format clean; Mypy clean
  47 files).
- Inspected: retrieval service search flow (legs → fuse →
  `_revalidate` → `build_evidence`), diagnostics/evidence models,
  search API explicit response mapping, health capability pattern
  (Phase 4B generation), config (pre-existing inert
  `reranker_enabled`/`rerank_candidates`/`reranker_model`
  fields), lifespan wiring, Phase 5A runner/smoke/evaluate CLI,
  test fakes.

## Design decisions

- **Hook point:** between `_revalidate` and `build_evidence` —
  reranking only reorders SQLite-revalidated candidates, so scope,
  index-version, and readiness guarantees are inherited unchanged.
- **Config default flip (deliberate):** `reranker_enabled`
  `True → False`. The flag was previously inert; default-on would
  have made every search degraded on machines without the local
  runtime. Existing test asserting env parsing unaffected.
- **No new hard dependency:** `sentence-transformers` is optional
  and lazily imported; availability = import-spec check only.
  Model load/download can only happen on an operator-enabled user
  machine, never in tests/sandbox/startup.
- **Fallback is total:** every failure mode returns exact RRF
  order + degraded + bounded `rerank_error`. Scores validated
  (length + finiteness) before use.
- **Deterministic ordering:** `(-score, RRF index, chunk_id)`;
  tail beyond top-N untouched.
- **Baseline protection:** rerank config keys recorded only when
  enabled, so the committed Phase 5A smoke baseline remains
  comparable with new disabled runs without modifying it.
- **Existing test update (one, intentional):**
  `test_search_api.py::test_search_happy_path_shape` asserted the
  exact `timing_ms` key set; the additive Phase 5B `rerank` key
  (and rerank response fields) are now asserted explicitly.
  No other existing expectations changed.

## Implementation order

1. Provider protocol + local provider (`providers/base.py`,
   `providers/reranking.py`).
2. Config defaults/validation/env.
3. Evidence fields → service hook + diagnostics.
4. Search API fields; health capability; lifespan wiring.
5. Evaluation: metrics/runner fields, smoke fake reranker,
   CLI `--rerank` + sqlite/live wiring.
6. Tests (fakes + suite), docs/specs, battery, commit.

## Hardening implementation notes

- Defaults changed deliberately (candidates 20→12, batch 16→4)
  per conservative-CPU requirement; only this phase's own new
  default assertions were updated — no production behaviour for
  disabled reranking changes, and the committed 5A baseline
  (disabled shape) still compares as `reproducibility`.
- Offline guarantee is structural (loader receives only a
  validated local directory; signature-adapted offline kwargs)
  rather than env-var based, because the installed
  sentence-transformers version cannot be inspected in this
  sandbox (installing it was out of scope).
- `uv lock` was run for metadata resolution only; the `rerank`
  extra's packages were not installed or downloaded as wheels
  for execution here.

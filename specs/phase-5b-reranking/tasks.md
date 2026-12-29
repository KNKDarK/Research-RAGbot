# Phase 5B tasks — optional reranking with RRF fallback

- [x] `RerankerProvider` protocol + `LocalCrossEncoderReranker`
      (lazy, no-download availability, finite-score validation)
- [x] Config: `RAG_RERANKER_ENABLED` default false (deliberate,
      documented flip from inert True), `RAG_RERANK_BATCH_SIZE`
      1..1024, existing model/candidates fields reused + validated
- [x] Service hook after SQLite revalidation: bounded top-N,
      deterministic (-score, RRF index, chunk_id) order, RRF tail
      preserved, child-chunk texts only
- [x] Explicit fallback matrix: unwired / unavailable / exception /
      malformed scores → exact RRF order + degraded + bounded error
- [x] Diagnostics: `rerank_applied`, `rerank_candidates`,
      `rerank_error`, `rerank` timing; evidence `rerank_score`
- [x] Search API additive fields; health `reranking` capability
      (never gates readiness); lifespan wiring (lazy, cheap)
- [x] Disabled = byte-identical Phase 4A/5A behaviour (no-op test)
- [x] Evaluation A/B: config keys only when enabled (committed 5A
      baseline untouched and still comparable), per-query rerank
      diagnostics, summary counts, fakes-mode `--rerank`, CLI
      guard for sqlite/live, incomparable-by-design comparison
- [x] Tests: provider unavailable path, fallback matrix, top-N/
      tie-break determinism, config bounds/env, health states,
      CLI A/B; one intentional existing-test update (search
      timing key set) explained in plan
- [x] Docs: spec/plan/tasks, backend README 5B section + env rows,
      `.env.example`, root README status
- [x] Full battery green; legacy untouched; no GPU/UI/reasoning/
      ranking-default changes; live local-model path unverified
      in sandbox (no package/model/downloads)

## Hardening pass

- [x] `RAG_RERANKER_MODEL_PATH` required for availability; bare
      model names never reach a loader; artifact validation
      (config/weights/tokenizer) with path-free bounded errors
- [x] Signature-adapted offline loader kwargs
      (`trust_remote_code=False`, `local_files_only=True` when
      supported); no global env mutation; lazy load + failure latch
- [x] Optional `rerank` extra in pyproject; uv lockfile updated
      (resolution only); normal install/tests need no heavy runtime
- [x] Defaults: enabled=false, candidates=12, batch=4,
      concurrency=1 (1..4); bounded-semaphore inference;
      single-candidate bypass; tokenizer truncation + char cap
- [x] `comparison_kind` labelling (reproducibility /
      configuration_ab / incomparable); 5A baseline untouched
- [x] Mocked-runtime offline tests + guarded real-model
      integration test (skips cleanly; unverified here)
- [x] Docs: README offline setup (manual model acquisition),
      defaults/concurrency/truncation, A/B kinds, integration
      command; `.env.example`; root README status

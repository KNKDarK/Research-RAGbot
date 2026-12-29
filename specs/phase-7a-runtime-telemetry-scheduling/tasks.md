# Phase 7A — Tasks (all complete unless noted)

## Config & storage
- [x] 7 typed/validated runtime settings + env vars (defaults:
      telemetry on, GPU inspection off, history 120, interval 5 s,
      lease TTL 30 s, heartbeat 10 s, poll 1.0 s)
- [x] Migration v6 `runtime_interactive_leases` + expiry index
- [x] `RuntimeLeaseRecord` + `RuntimeLeaseRepository`
      (acquire/heartbeat/release/list_active/reap_expired)
- [x] Existing tests bumped schema 5 → 6 (only intentional change)

## Runtime package
- [x] `telemetry.py`: stdlib system collector (unknown ≠ 0),
      fixed-argv bounded `nvidia-smi` collector, throttled bounded
      history service, failure-degrading snapshots
- [x] `metrics.py`: bounded content-free aggregates, outcomes,
      deferrals, coordination failures, reranker fallbacks
- [x] `leases.py`: handle/manager/gate with documented
      coordination-failure policy
- [x] `coordinator.py`: cached `/api/ps` inspection + diagnostics

## Providers & instrumentation
- [x] `OllamaClient.list_running_models()` read-only `/api/ps`
- [x] Retrieval/evidence timing instrumentation (optional)
- [x] Generation TTFT/total/outcomes + notes timing (single + MP)
- [x] `embedding_batch` timing + deferral metrics in indexing

## Leases & scheduling
- [x] Single-paper lease: acquire in prepare, heartbeat in stream,
      release on completed/cancelled/failed/disconnect/prepare-fail
- [x] Multi-paper lease: acquire in prepare, heartbeat in notes +
      synthesis, release on all terminal paths incl. collection error
- [x] Indexing gate checkpoint before each embedding batch with
      job-lease heartbeats while waiting; worker wiring (SQLite gate)
- [x] Lifespan wiring (one coordinator/metrics/lease manager shared)

## API
- [x] `GET /api/v1/runtime` (bounded, content-free, read-only;
      503 before lifespan; readiness unaffected)

## Tests (71 new; battery 630 passed / 11 skipped)
- [x] `test_runtime_telemetry.py` — collectors, GPU matrix, service
      throttle/bounds, metrics privacy/bounds/thread-safety
- [x] `test_runtime_leases.py` — repository (two connections),
      manager/gate failure policy, single + MP lease lifecycles
- [x] `test_runtime_indexing_gate.py` — checkpoint unit, lost-lease,
      defer→resume, started-batch-completes; two-process smoke
      (opt-in via `RAGBOT_TWO_PROCESS_SMOKE=1`, verified passing;
      skips by default — a skip is not verification)
- [x] `test_runtime_api_ollama.py` — `/api/ps` validation + read-only
      proof, coordinator states, runtime endpoint, config
      validation, v5→v6 preservation
- [x] Guarded live `/api/ps` integration test (self-skips without
      Ollama; **live GPU/Ollama behavior remains unverified**)

## Docs
- [x] `specs/phase-7a-runtime-telemetry-scheduling/{spec,plan,tasks}.md`
- [x] Backend README Phase 7A section; `.env.example` runtime vars;
      root README status line (no adaptive-offload claim)
- [x] 6B deferred-evidence citation limitation documented
      (spec §10, README, `multi_paper.py` docstring) — pre-release fix

## Verification
- [x] Full battery green; Ruff + format + Mypy clean
- [x] CPU-only startup/workflows functional (all tests fake-provider)
- [ ] Live Ollama `/api/ps` + real GPU inspection — **unverified**
      (no reachable services in the build sandbox; guarded tests skip)

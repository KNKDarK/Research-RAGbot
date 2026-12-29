# Phase 7A — Implementation Plan

Ground truth: 6B at `4e5c881` on `arena/d1e5c6bf-research-ragbot`
(pre-change battery 559 passed / 10 skipped; Ruff/format/Mypy clean).

## Order of work

1. **Config** — 7 validated runtime settings + env parsing in
   `ragbot/config.py` (existing inert `offload_*`/`execution_mode`
   untouched).
2. **Storage** — migration v6 `runtime_interactive_leases` (+ expiry
   index), `RuntimeLeaseRecord`, `RuntimeLeaseRepository`
   (acquire reaps expired in-transaction; heartbeat only renews
   unexpired rows; ISO-Z timestamps via `utc_now_iso`).
3. **Runtime package** (`ragbot/runtime/`):
   - `telemetry.py` — `GpuInfo`/`SystemSample`/`TelemetrySnapshot`,
     stdlib `SystemTelemetryCollector`, fixed-argv
     `NvidiaSmiGpuCollector`, throttled bounded `TelemetryService`.
   - `metrics.py` — bounded `RuntimeMetrics` (fixed op set/outcomes).
   - `leases.py` — `InteractiveLeaseHandle` (throttled inline
     heartbeat, idempotent release), `InteractiveLeaseManager`
     (failure → `None` + metric), `LeaseBackgroundGate` (read
     failure → deferred=True), `BackgroundGate` protocol.
   - `coordinator.py` — `RuntimeCoordinator` owning metrics,
     telemetry, lease repo/manager/gate, cached `/api/ps`
     inspection, and the `diagnostics()` payload.
4. **Ollama** — `RunningModel` + read-only
   `OllamaClient.list_running_models()` (`GET /api/ps`, shape
   validation, absent fields → `None`).
5. **Instrumentation** (optional-injected everywhere; `None` = off):
   retrieval timings + reranker engagement/fallback; 6A evidence
   collection timing; generation TTFT/total/outcomes (single +
   multi-paper); notes-extraction timing inside `_drain_notes`;
   `embedding_batch` timing + deferral recording in indexing.
6. **Generation leases** — acquire after slot in `prepare` /
   `prepare_multi_paper`; heartbeat per streamed chunk (throttled);
   release on every terminal path incl. GeneratorExit, prepare
   failures, idempotency races, collection failure.
7. **Worker gate** — `_wait_for_background_slot` checkpoint before
   each embedding batch in `IndexingService.index_document`
   (job-lease heartbeat while waiting); threaded through
   `IndexingWorker`/`build_indexing_worker`/`ragbot/worker.py`
   with a SQLite-backed gate (cross-process).
8. **Wiring** — lifespan builds metrics/telemetry/coordinator,
   shares slots/cancel registry + lease manager with both
   generation services; `GET /api/v1/runtime` router.
9. **Tests** — telemetry/GPU failure matrix, metrics bounds/privacy,
   lease repository two-connection semantics, generation lease
   lifecycles (completed/cancelled/failed/disconnect/coordination
   failure), gate checkpoint + started-batch-completes, API
   shape/privacy, config validation, v5→v6 preservation, opt-in
   two-process smoke, guarded live `/api/ps` integration test.
10. **Docs** — this spec set, backend README §7A, `.env.example`,
    root README status line (no adaptive-offload claim).

## Invariants preserved

Legacy app/tests untouched; no ranking/prompt/citation/chunking
changes; SSE shapes unchanged; sequential defaults unchanged when
coordination is not configured; skipped integration tests are never
reported as live verification.

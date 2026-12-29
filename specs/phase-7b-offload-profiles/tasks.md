# Phase 7B — Tasks (all complete unless noted)

## Capability discovery
- [x] `ProviderCapabilities` contract (placement management,
      layer request/control, inspection, apply boundary, reload,
      catalog, layer metadata, allowlist)
- [x] `OllamaAdapter`: provider-managed, explicit layer control
      unsupported, no layer option ever sent (payload tests),
      probe-client catalog/version, reliable layer count = None
- [x] `OllamaClient` profile options: allowlist enforced client-side,
      applied per-request, resettable

## Profiles & persistence
- [x] Migration v7: `offload_profiles` + `offload_benchmark_runs`
- [x] Repository: identity upsert (state preserved), bounded
      retention (10 runs/profile), transactional recording
- [x] Deterministic profile IDs; fingerprint/identity staleness
      (model/runtime/context/hardware changes verified by tests)
- [x] Active selection persisted in kv; startup restores only
      verified+compatible (never unverified/experimental)

## Benchmark runner
- [x] `BenchmarkEngine`: fixed synthetic prompt, warmup/measured
      accounting, TTFT/total, provider load/prompt-eval/eval
      extraction, provider-only throughput, memory before/after,
      OOM-like classification, bounded reasons
- [x] Classification: verified / not_beneficial (vs active baseline
      using `offload_min_improvement`) / rejected (+ stale by caller)
- [x] Verification guard: non-production adapters cannot record claims
- [x] CLI: capabilities/profiles/status read-only (no inference);
      benchmark requires `--allow-model-inference`, exact catalog
      match (never pulls), lease-coordinated bounded idle wait,
      never activates; activate gates unverified behind
      `--experimental`, refuses stale

## Transitions
- [x] Admission gate atomicity (single condition lock), bounded
      entrant wait → `RuntimeTransitioning` (HTTP 409)
- [x] Transition procedure: drain wait, coordination lease, apply,
      persist, rollback to previous on failure, latched error
- [x] Concurrent transitions rejected deterministically
- [x] Single + MP generation tokens released on all terminal paths
      incl. disconnect/GeneratorExit (tested)
- [x] Pending-intent application at idle admission; CLI records intent

## Diagnostics
- [x] `GET /api/v1/runtime` offload block: capabilities, active
      profile, requested vs observed, verified-compatible count,
      last benchmark, transition state/error, autonomous controller
      `not_implemented`; lightweight, content-free

## Tests (38 new unit + 4 guarded integration; battery below)
- [x] `test_offload_capabilities_profiles.py` (10)
- [x] `test_offload_benchmark.py` (14)
- [x] `test_offload_transitions.py` (14)
- [x] `tests/integration/test_offload_integration.py` (4 guarded:
      capability / CPU benchmark / NVIDIA / AMD — all skip here)
- [x] Schema 6→7 bumps + v6→v7 preservation + 7A diagnostics-shape
      updates (intentional, explained in spec)

## Docs
- [x] `specs/phase-7b-offload-profiles/{spec,plan,tasks}.md`
- [x] Backend README Phase 7B section; `.env.example`
      `RAG_PROFILE_TRANSITION_WAIT_SECONDS`; root README status
      (calibrated manual profiles only; autonomous = later phase)

## Verification
- [x] Full battery green; Ruff/format/Mypy clean (see PR)
- [x] CPU-only startup/workflows functional (fake-provider tests)
- [ ] Live CPU/NVIDIA/AMD behavior — **unverified** (no reachable
      Ollama/GPU in sandbox; guarded tests skip; skip ≠ verification)
- [ ] Real benchmark commands for an operator host are documented
      in the final report (exact commands, separate GPU vendors)

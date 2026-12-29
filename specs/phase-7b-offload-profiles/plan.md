# Phase 7B — Implementation Plan

Ground truth: 7A at `f459194` (preflight battery 630 passed /
12 skipped; Ruff/format/Mypy clean). Legacy files untouched; no
ranking/prompt/citation/chunking changes.

## Order of work

1. **Config** — `profile_transition_wait_seconds` (default 60,
   (0,600]) + `RAG_PROFILE_TRANSITION_WAIT_SECONDS`;
   `offload_min_improvement` gains its first consumer (benchmark
   comparison requirement); observation/cooldown/max-step stay
   reserved for the future controller.
2. **Storage** — migration v7 (`offload_profiles`,
   `offload_benchmark_runs`), records, `OffloadProfileRepository`
   (identity upsert preserving state, bounded retention pruning,
   transactional run+state recording, bounded reasons).
3. **Capability contract** (`runtime/capabilities.py`) +
   `OllamaAdapter` (provider-managed, explicit layer control
   unsupported, allowlist `num_ctx|num_predict|temperature`,
   short-timeout probe client for catalog/version) +
   `OllamaClient.set_profile_options/generation_options`
   (client-side allowlist defense in depth).
4. **Profiles** (`runtime/profiles.py`) — hardware fingerprint,
   deterministic identity hash, `provider_default` construction,
   compatibility/staleness checks; shared kv keys.
5. **Coordinator** — admission gate (`enter_generation` tokens,
   pending-intent processing), transition barrier (atomic start,
   bounded idle wait, coordination lease, apply, rollback,
   persisted active/desired kv), startup restore (verified +
   compatible only), extended diagnostics.
6. **Generation hooks** — optional coordinator on both services;
   token acquired before slot, released on every lease-release
   path + stream finally; `RuntimeTransitioning` → HTTP 409
   `runtime_transitioning` in chats + reasoning APIs.
7. **Benchmark engine + CLI** (`runtime/benchmark.py`,
   `ragbot/offload_admin.py`) — fixed synthetic workload, honest
   extraction, classification, lease-coordinated opt-in runner;
   capabilities/profiles/status read-only.
8. **Lifespan** — one generation client shared by adapter +
   both services; inspection client for `/api/ps` + probes;
   startup restore call.
9. **Tests** — capabilities/profiles (10), benchmark+CLI (14),
   transitions incl. generation lifecycles (14); schema bumps
   6→7; 7A diagnostics-shape updates; guarded live integration
   tests (4, self-skip here).
10. **Docs** — this spec set, backend README §7B, `.env.example`,
    root README status (manual profiles only, subject to provider
    support; autonomous adaptation explicitly not implemented).

## Invariants preserved

No autonomous selection; no mid-generation option changes; no
model load/pull/unload anywhere in 7B paths; requested options
never rendered as observed placement; CPU-only operation needs no
offload configuration; skipped tests never reported as verification.

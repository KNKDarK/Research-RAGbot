# Phase 7B — Calibrated Manual Offload Profiles (Specification)

## 1. Goal

Build the verified profile catalog that later adaptive offloading
(Phase 7C autonomous control) will need: provider capability
discovery, explicit reproducible profiles, operator-opt-in
benchmarking, honest verification states, and safe manual profile
transitions at idle request boundaries. **No autonomous selection,
no continuous layer adjustment, no live migration, no restart of
Ollama, no second inference runtime, and no acceleration claim from
device detection.**

Preflight baseline (actual): HEAD `f459194`, battery
630 passed / 12 skipped, Ruff/format/Mypy clean.

## 2. Provider capability contract (`ragbot/runtime/capabilities.py`)

`ProviderCapabilities` separates the concepts the discovery must
distinguish: placement management (`provider_managed|explicit|
unknown`), explicit generation-option support, GPU-layer *request*
support, `explicit_layer_control` (`supported|unsupported|unknown`),
actual placement inspection, apply boundary (`request|model_load|
none|unknown`), explicit model reload, model catalog verification,
reliable layer-count metadata, and the adapter's option allowlist.

Conservative defaults: unknown/provider-managed unless the adapter
verifies support. GPU detection (7A telemetry) is never consulted
here and never implies control. `/api/ps` and `size_vram` never
reveal a layer count or CPU/GPU split. A requested option is never
reported as observed placement. No `num_gpu`, `num_thread`,
`main_gpu`, or `tensor_split` is sent. No monkey-patching, Modelfile
edits, server restarts, or process-environment changes.

**Ollama adapter stance (enforced by tests):** placement is
provider-managed; deterministic arbitrary layer counts cannot be
supported safely (no reliable layer metadata, no observable layer
placement), so `explicit_layer_control="unsupported"`,
`gpu_layer_request=False`, `placement_inspection=False`,
`model_reload=False`, `layer_count_metadata=False`. The only
honestly representable profile is `provider_default` with
allowlisted generation options (`num_ctx`, `num_predict`,
`temperature` — the exact keys the implemented payload already
uses), applied per request. CPU-requested and explicit-layer
profiles are rejected with actionable unsupported errors rather
than silently mapped to default. No llama.cpp adapter is added to
simulate completion.

## 3. Profile model & identity (`ragbot/runtime/profiles.py`)

Framework-neutral `OffloadProfileRecord`: stable ID, provider,
exact model, kind (`provider_default|cpu_requested|
provider_managed_gpu|explicit_gpu_layers`), allowlisted requested
options, calibration `num_ctx`/`num_predict`, total/requested layer
counts (only from reliable metadata / actually supported explicit
profiles — always `NULL` for Ollama in 7B), observed placement
(separate field, `NULL`=unknown), hardware/runtime fingerprint,
verification state (`unverified|verified|not_beneficial|rejected|
stale`), bounded failure reason, benchmark summary, timestamps.

Profile ID = hash of the full identity (provider, model, runtime
version or `unknown`, kind, options, context config, layer fields,
hardware fingerprint). Changing LLM/runtime/context/options/
hardware yields a different profile; stale results never carry
over. "Requested five GPU layers" (hypothetically, on a future
explicit adapter) would be reported as requested, never as
verified-on-GPU. Verified means *executed successfully under a
real opt-in benchmark with a compatible fingerprint* — not faster.
Fake-provider mechanics runs cannot mint verified claims
(structural guard: `record_verification` requires a production
adapter).

## 4. Persistence (schema v7)

`offload_profiles` + `offload_benchmark_runs` (FK cascade).
Low-frequency metadata only — no paths, env dumps, secrets, raw
provider responses, prompts, or content. Retention: at most 10
runs per profile (pruned transactionally); profile row carries the
latest bounded summary. Active selection persists as kv
(`offload.active_profile_id` + experimental flag; desired-intent
keys for CLI activation). Startup never loads a model, runs a
benchmark, or restores an unverified/experimental profile; a
*verified compatible* profile's options (in-memory only) are
restored. Migration v6→v7 preserves all schema-v6 data (tested).

## 5. Benchmark runner (`ragbot/runtime/benchmark.py`, `ragbot/offload_admin.py`)

```
python -m ragbot.offload_admin capabilities     # read-only, no inference
python -m ragbot.offload_admin profiles         # read-only
python -m ragbot.offload_admin status           # read-only
python -m ragbot.offload_admin benchmark --profile <id|default> \
    --allow-model-inference [--runs N] [--warmup N]
python -m ragbot.offload_admin activate --profile <id> [--experimental]
```

Safety: explicit `--allow-model-inference` required (exit 2
without); missing model is never pulled (exact catalog match via
`/api/tags` required when the catalog is verifiable; unreachable
catalog aborts); incompatible profile is marked `stale` and refused;
foreground idleness is coordinated through the 7A interactive lease
(bounded wait `profile_transition_wait_seconds`, own benchmark
lease held during the run, recheck after acquiring); fixed
synthetic prompt only; identical workload/warmup/measured counts
across profiles; benchmarking never activates the profile.

Measurement (honest): warmup/measured accounting, TTFT, total
duration, provider `load_duration`, `prompt_eval_*`, `eval_*`
(ns→ms), tokens/second **only** from provider eval count/duration,
memory available before/after when telemetry is on, bounded
reasons for errors/timeouts/empty output/OOM-like failures.
Fragment rates are estimates and never qualify throughput
verification. Outcomes: `verified` (executed OK, compatible
fingerprint), `not_beneficial` (executed but improvement over the
active verified baseline < `offload_min_improvement` — now
consumed as the comparison requirement), `rejected` (failed/
unsupported/timeout/invalid), `stale` (identity mismatch).
Failures preserve the previous active profile.

## 6. Idle transition barrier (`RuntimeCoordinator`)

Permitted only when: no generation active or mid-preparation
(single + multi-paper streams count, incl. note extraction), no
other transition running, background work coordination lease
acquired, target compatible/eligible. Procedure: atomically set
transitioning (single condition lock — admission check and barrier
start are atomic) → bounded-wait for admissions to drain → acquire
coordination lease (abort if unavailable) → apply via adapter →
record applied profile/options separately from observed placement
→ persist kv → release barrier. Entrants during a transition wait
boundedly, then receive `RuntimeTransitioning` (HTTP 409
`runtime_transitioning`). A request finishes under its starting
profile; options never change mid-stream. Concurrent transitions
are rejected deterministically (`TransitionInProgress`). Apply
failure restores the previous profile where supported and latches
a bounded `last_error`. Cancel/disconnect/GeneratorExit release
admission tokens on every terminal path (tested). CLI activation
records intent; the API applies it atomically at the next idle
admission. Unverified profiles require `--experimental`; stale
profiles are always refused; experimental profiles are never
auto-restored at startup and are ineligible for any future
automatic selection without verification. Activation never runs a
benchmark. The application tracks only its own requests — external
Ollama clients are outside its control (documented limitation).

## 7. Diagnostics (`GET /api/v1/runtime`)

`offload` block now: `autonomous_controller: "not_implemented"`,
`control: "unmanaged"`, `provider_capabilities`,
`explicit_layer_control`, `active_profile {id,kind,state,
experimental}`, `requested_options` (allowlisted applied values),
`observed_placement` (or `null`), `compatible_verified_profiles`,
`last_benchmark`, `transition {state, desired_profile_id,
last_error}`. No arbitrary option submission, no load/unload
controls, no shell, no paths/env/secrets/raw responses/content.
No numeric layer split is ever reported without reliable runtime
observation. The endpoint stays lightweight (cached inspection,
throttled telemetry; no benchmark/load/GPU-tool invocation).

## 8. Preserved behavior

Default provider behavior unchanged unless an operator activates a
profile. CPU-only startup/workflows need no offload configuration;
missing GPU telemetry never blocks provider-default operation.
Embedding/generation models, chunking, and index versions never
change during transitions. 7A leases, 4B idempotency, cancellation,
reconciliation, and worker backpressure unchanged. Single + MP
answer/citation behavior unchanged; the 6B deferred-evidence
citation limitation remains documented, not fixed.

## 9. Live verification status (actual)

Sandbox has no reachable Ollama/GPU: guarded integration tests
(capability inspection, CPU benchmark gated by
`RAGBOT_LIVE_BENCHMARK=1`, NVIDIA by `RAGBOT_NVIDIA_BENCHMARK=1`,
AMD by `RAGBOT_AMD_BENCHMARK=1`) all self-skip. **Live CPU/NVIDIA/
AMD behavior is unverified.** Nothing was downloaded or pulled;
Ollama/GPU global configuration unchanged.

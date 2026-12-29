# Phase 7A — Runtime Telemetry & Cooperative Scheduling (Specification)

## 1. Goal

Add CPU-first runtime telemetry, honest read-only Ollama/GPU
capability inspection, bounded content-free inference metrics, and
cooperative foreground/background scheduling on top of Phase 6B
(commit `4e5c881`). Phase 7A is the measuring + deferring foundation
for later adaptive offloading (Phase 7B). It changes **no** model
placement, model loading, layer counts, retrieval ranking, reranking
defaults, chunking, embeddings, prompts, or citation behavior.

## 2. Non-goals (explicit)

- No adaptive GPU offloading, model placement/reload, layer-count
  selection, or live migration. `execution_mode` and the `offload_*`
  settings remain reserved metadata; their values are inert.
- No runtime installation, no GPU tools/drivers, no environment
  overrides, no model pulls/loads/unloads.
- No UI, no query rewriting, no reasoning classification/planner LLM,
  no legacy-app (`app.py`/`engine.py`) changes.

## 3. Configuration (`ragbot/config.py`)

Typed, validated settings following existing conventions:

| Setting | Env var | Default | Validation |
|---|---|---|---|
| `runtime_telemetry_enabled` | `RAG_RUNTIME_TELEMETRY_ENABLED` | `true` | bool |
| `runtime_gpu_inspection_enabled` | `RAG_RUNTIME_GPU_INSPECTION_ENABLED` | `false` | bool |
| `runtime_telemetry_history_size` | `RAG_RUNTIME_TELEMETRY_HISTORY_SIZE` | `120` | 1..1000 |
| `runtime_telemetry_interval_seconds` | `RAG_RUNTIME_TELEMETRY_INTERVAL_SECONDS` | `5.0` | (0, 3600] |
| `interactive_lease_ttl_seconds` | `RAG_INTERACTIVE_LEASE_TTL_SECONDS` | `30` | >= 5 |
| `interactive_lease_heartbeat_seconds` | `RAG_INTERACTIVE_LEASE_HEARTBEAT_SECONDS` | `10` | 1..TTL-1 |
| `background_poll_interval_seconds` | `RAG_BACKGROUND_POLL_INTERVAL_SECONDS` | `1.0` | (0, 60] |

CPU-only operation needs no optional packages or GPU tools. No
unbounded threads/processes/queues/history are introduced anywhere.

## 4. Telemetry (`ragbot/runtime/telemetry.py`)

- Injectable collectors; framework-neutral `TelemetrySnapshot`
  (collected_at ISO, monotonic timestamp, logical CPU count, CPU
  utilization %, load average, total/available memory, process RSS,
  `GpuInfo`).
- **Unknown is not zero.** CPU% is `None` until a second sample
  exists; any field the platform cannot supply is `None`
  (unavailable/unknown), never a fabricated 0.
- `SystemTelemetryCollector` is stdlib-only (`/proc` on Linux);
  missing data degrades to `None` fields.
- `NvidiaSmiGpuCollector` (opt-in via
  `runtime_gpu_inspection_enabled`) runs a **fixed argv**
  (`nvidia-smi --query-gpu=name,memory.total,memory.free
  --format=csv,noheader,nounits`), no shell, bounded timeout (2 s).
  Missing tool → `unknown`; non-zero/timeout/malformed →
  `unavailable`; successful empty output → `not_detected`; valid
  rows → `available` with tool-reported name/VRAM only. Detection
  never implies acceleration, layer counts, or placement.
- `TelemetryService` throttles collection to
  `runtime_telemetry_interval_seconds`, keeps a bounded in-memory
  history (`deque(maxlen=history_size)`), never samples in
  `latest()`, and degrades to the last good snapshot (or `None`)
  with a `collection_failures` counter. Telemetry failure can never
  fail startup or any core path. No telemetry is written to SQLite.

## 5. Ollama inspection (`OllamaClient.list_running_models`)

Read-only `GET /api/ps` through the existing transport conventions
(bounded timeout, typed `OllamaError`). Only returned fields are
exposed (`name`, `model`, `size`, `size_vram`, `expires_at` via
`RunningModel`); absent/invalid fields map to `None`. Older servers
without the endpoint surface `OllamaError(status=404)`; the
coordinator reports inspection `unsupported`. No shell is used, and
nothing is ever loaded/unloaded/pulled/reloaded. Presence in the
running list does not prove the configured model is healthy, and no
layer split / partial-offload claim is ever derived from `size_vram`.

## 6. Metrics (`ragbot/runtime/metrics.py`)

Process-local, thread-safe, bounded aggregates over a fixed
operation set (`retrieval_total`, `retrieval_dense`,
`retrieval_lexical`, `reranker`, `evidence_collection`,
`notes_extraction`, `synthesis` (reserved), `generation_ttft`,
`generation_total`, `embedding_batch`): count, total/avg/max/last ms,
bounded recent samples (50), fragment counts (labelled
`*_estimate` — streamed fragments are estimates), provider
`eval_count` totals **only when the provider supplied them**.
Separate fixed counters: generation outcomes
(completed/cancelled/failed/interrupted), background deferral
episodes + seconds, coordination failures, reranker fallbacks.
The recording API accepts only numbers/enums — no query, paper,
prompt, answer, citation, or secret text can enter metrics by
construction. No metrics database or external service. SSE
order/text are untouched by instrumentation.

## 7. Durable interactive lease (schema v6)

`runtime_interactive_leases` (id, request_id, owner, acquired_at,
heartbeat_at, expires_at + expiry index) stores **transient
coordination state only** — it is not a second state machine; the
Phase 4B generation-request idempotency remains authoritative.

- Foreground generation acquires a lease after validation/slot
  acquisition, before expensive model work (single-paper: before
  retrieval; multi-paper: before 6A collection).
- Heartbeats are inline and throttled (`maybe_heartbeat` on the
  streaming path; no thread per token/request).
- Release on every terminal path: completed, cancelled, failed,
  interrupted/reconciled, client disconnect (GeneratorExit),
  prepare-time failure, and idempotency race loss.
- Expiry = stale: expired rows never block; acquisition reaps them
  transactionally; heartbeat cannot revive an expired/released row.
  A crashed API process therefore cannot pause background work
  forever (bounded by TTL).
- Transactions make leases work across independent connections and
  processes (verified by two-connection tests and an opt-in
  two-process smoke).
- **Coordination-failure policy (documented, conservative):** if
  lease acquisition fails, generation proceeds lease-less with a
  `coordination_failures` metric (degraded diagnostics, never a
  half-created request). If the gate cannot read lease state,
  background work defers for that poll (never falsely reports
  "not deferred"); the worker still heartbeats its job lease, so a
  persistent store failure surfaces as `LeaseLostError`, not a spin.

## 8. Cooperative backpressure

`IndexingService.index_document` checks the background gate at the
safe checkpoint before each **new embedding batch**:

- Active generation (unexpired lease) → worker waits, polling every
  `background_poll_interval_seconds` (no busy-spin), heartbeating
  its job lease so the job cannot be stolen and durable state stays
  `embedding` (never ready/failed/completed while waiting).
- An already-started bounded provider call always finishes; only
  the next batch boundary waits. Embedding batches already produced
  proceed to upsert/indexing unchanged.
- Auto-resume on lease release/expiry; deferral episodes/seconds
  are metered; `embedding_batch` latency is metered per batch.
- Parsing/chunking policy is unchanged (foreground generation only
  pauses embedding). Direct query embedding/reranking during
  generation is retrieval work, not background work, and is not
  gated. The worker never holds the foreground generation
  semaphore. Sequential defaults are unchanged when no gate is
  configured. Only generation triggers backpressure in 7A.

## 9. Diagnostics API — `GET /api/v1/runtime`

Read-only, existing envelope conventions (503 before lifespan).
Returns bounded: `execution_mode` (metadata only),
`telemetry_enabled`, `coordination_status` (`ok|degraded`),
`background_deferred`, `active_interactive_leases`,
`active_generations`, `generation_slots`, `metrics` (Section 6),
latest `telemetry` snapshot or `null`, Ollama inspection state
(from the cached `/api/ps` read; `ok|unavailable|unsupported|
not_configured`), and `offload: {status: "not_implemented",
control: "unmanaged"}`. No paths, environment values, secrets, raw
provider responses, or content. The endpoint triggers no model
load and no heavy collection (telemetry/Ollama reads are throttled
and cached), and liveness/readiness do not depend on it.

## 10. Known limitation carried from 6B (documentation only)

Deferred-evidence chunks processed into notes may sit outside the
final bundle citation map. Claims derived solely from such
deferred-only notes must not be presented as evidence-backed cited
claims. Citation validation still only links bundle labels, but a
focused pre-release hardening fix is required; 7A documents it
(module docstring + README) and does not redesign synthesis.

## 11. Phase 7B preview (not in 7A)

Calibrated per-tier timing profiles from these metrics, plus
request-boundary transitions (decided between requests, never
mid-request live migration). Live status remains: not implemented.

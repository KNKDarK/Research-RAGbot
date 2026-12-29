# Phase 4B plan — generation, SSE streaming, chats, citations

## Preflight

- Baseline at Phase 4A commit `aee1057`: battery green before changes
  (300 passed, 5 skipped; Ruff/format clean; Mypy clean 35 files).
- Sandbox has no Ollama/Qdrant running → deterministic fakes for unit
  tests; live behaviour covered by opt-in integration tests and
  reported as unverified until run with services up.
- Inspected: READMEs, Phase 3/4A specs, config, provider protocols,
  Ollama `generate` + transport, retrieval service/evidence, search
  API errors, chats/messages/citations schema + `ChatRepository`,
  lifespan/middleware. Existing `generate()` kept (only provider
  tests consume it); chats schema needed one minimal migration (v4).

## Order of implementation

1. **Config**: `generation_timeout_seconds=120` (>0),
   `generation_slots` range-validated 1..8 (existing setting reused
   as concurrency bound). No `llm_model` requirement added anywhere.
2. **Protocol** (`providers/base.py`): `GenerationChunk` +
   `generate_stream` on `GenerationProvider`.
3. **Ollama streaming** (`providers/ollama.py`): `StreamTransport`,
   urllib streaming transport with guaranteed close,
   `generate_stream` (incremental UTF-8 + JSON-lines reassembly,
   typed errors, thinking-field isolation, terminal-info passthrough).
4. **Schema v4**: `generation_requests` table (+unique idempotency
   key) and `messages.status`; `GenerationRequestStatus` state
   machine; records; `GenerationRequestRepository` (create/finish
   exactly-once/reconcile); `ChatRepository` +`status`, `list_chats`,
   `get_message`.
5. **Prompt + citations** (`generation/prompt.py`, `citations.py`):
   grounded single-turn prompt with untrusted-data delimiting and
   approximate budget trimming; strict `[E<digits>]` validation
   against the supplied evidence set only.
6. **Service** (`generation/service.py`): prepare (config/chat/
   idempotency/slot/retrieval/persist user+running) split from
   stream (accepted→evidence→generating/no_evidence→token*→terminal);
   cooperative cancel + disconnect-as-cancelled; terminal-only
   persistence; startup reconciliation hook.
7. **API** (`api/chats.py`): chat CRUD, SSE stream with pre-stream
   HTTP errors vs post-start `error` events, cancel endpoint,
   evidence detail; `ChatApiError` handler in `main.py`; lifespan
   builds `GenerationService` (own Ollama client with generation
   timeout) and reconciles interrupted requests before serving.
8. **Readiness**: `generation` dependency
   (not_configured/ready/unavailable/model_not_installed); overall
   readiness unchanged; liveness untouched.
9. **Tests**: streaming reassembly/failures/closure; prompt
   grounding/budget; citation matrix (E1 vs E10, unknown, malformed,
   out-of-scope); service states (completed/no-evidence/degraded/
   failed/cancelled/disconnect/replay/conflict/busy/in-progress/
   reconcile); API SSE bytes/order/unicode, pre-stream envelopes,
   cancel, evidence detail, missing-model isolation; config bounds;
   readiness capability states; existing tests updated only for
   schema v4 (version 3→4, tables/migration list).
10. **Docs**: `backend/.env.example`, this spec tree, backend README
    Phase 4B, root README status.

## Key decisions

- **Sync generator + Starlette threadpool** for SSE: one bounded
  thread per active stream; provider HTTP reads run there, never on
  the event loop; close-on-disconnect propagates into the transport.
- **Pre-stream retrieval**: evidence (and index/config errors) are
  resolved before the SSE response starts, so dependency failures
  keep HTTP semantics; only generation itself streams.
- **Assistant row only when text exists**: zero-output terminal
  states are recorded on the request row alone — honest, and avoids
  fake empty answers. Empty-but-done model output is a failure.
- **Replayed terminals**: same key+payload after completion returns
  the persisted `done` (same assistant id) without calling the model.

## Verification status

- Unit: fake generation provider with scripted fragments/failures/
  gates; fake embeddings/Qdrant via real RetrievalService; real
  temp-SQLite FTS5.
- Integration (skipped without servers): real Ollama streaming with
  the exact configured model only if already installed; isolated
  end-to-end (unique alias, disposable appdata) gated on Ollama +
  Qdrant + both models present. Nothing is ever pulled.
- **Unverified in sandbox**: real Ollama stream wire behaviour and
  real generation quality/citation adherence (no services running).

# Phase 6B plan — multi-paper answer synthesis

## Approach

1. **Storage (migration v5):** `generation_requests` gains
   `mode`, `matrix_hash`, `subquestions_json`, `rounds_used`,
   `coverage_json`. `GenerationRequestRecord` reads them with
   pre-6B defaults; repository create/finish accept them as
   optional kwargs (single-paper callers unchanged).

2. **Shared generation runtime:** `GenerationService.__init__`
   accepts injected `slots`/`cancel_events`/`cancel_lock`;
   lifespan builds one semaphore + registry and shares them with
   both services, so the concurrency bound and cancel endpoint
   cover both modes. Stream event dataclasses gain additive
   optional fields (`batch`/`total_batches`, `coverage`,
   `rounds_used`, `deferred_unprocessed`, `context_truncated`).
   Query/client-request validation extracted to a shared helper.

3. **Prompts + parser** (`generation/multi_paper_prompts.py`):
   strict notes format + deterministic parser (allocated-label
   and deferred-chunk modes), notes/deferred prompt builders with
   context-cap admission, deterministic no-evidence notes,
   deferred-note merge rules, synthesis prompt builder (notes
   first, cited evidence blocks first, recorded omissions).

4. **Service** (`generation/multi_paper.py`):
   `MultiPaperGenerationService(GenerationService)` —
   `prepare_multi_paper` (validation → model → chat → facet
   resolution → idempotency → slot → one 6A collection →
   persist running row, or persist-failed on collection error)
   and `stream_multi_paper` (evidence_collecting → evidence →
   batched notes → deferred rounds → synthesizing → tokens →
   citation validation → terminal persistence), reusing the
   inherited replay/cancel/reconcile machinery.

5. **API** (`api/reasoning.py`): `POST /answer` with the 4B-style
   pre-stream error mapping onto the standard envelope, plus an
   SSE serializer for the multi-paper event shapes.

6. **Refactor (behaviour-preserving):** 6A facet resolution
   extracted to module-level `resolve_facets` shared by 6A/6B.

## Key decisions

- **Notes via `generate_stream` drain** (not `generate`): gives
  cooperative cancellation between fragments and a uniform
  truncation signal (missing done record / `done_reason`).
- **Collection failures persist `failed`** instead of pre-stream
  envelope errors: the matrix was attempted; the failure is a
  generation outcome, replayable/conflict-detectable like any
  other terminal request.
- **Malformed round-1 notes fail the request; malformed deferred
  notes only stop deferred rounds** (primary notes remain valid
  evidence; remainder warned as unprocessed).
- **No-evidence papers never reach the model** — deterministic
  notes keep them represented without hallucination surface.
- **Class-subclass reuse over duplication:** slots, cancel,
  idempotency, replay, reconciliation inherited; only 6B stages
  are new code paths.

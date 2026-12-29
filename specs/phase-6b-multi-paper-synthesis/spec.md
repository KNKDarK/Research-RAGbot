# Phase 6B — Multi-paper answer synthesis over the 6A evidence matrix

## Purpose

Answer a question across an **explicitly selected** paper set by
synthesising over the Phase 6A evidence bundle: batched
evidence-note extraction, bounded deferred-evidence rounds, one
final grounded synthesis streamed over SSE, citations validated
against the bundle label map only, and honest per-paper coverage
in persistence and events. Multi-paper mode is triggered **only**
by explicit `document_ids` selection (no classifier/planner LLM,
no query rewriting). Direct single-paper chat, search, reranking,
chunking, embeddings, and index activation are unchanged.

## Endpoint

`POST /api/v1/reasoning/answer` (SSE)

Request: `chat_id`, `query` (≤2000 chars, the 6A bound),
`document_ids` (required, explicit, ordered, 2–12 by default per
6A configuration), optional `subquestions` (≤3, 6A validation),
`client_request_id` (Phase 4B idempotency, ≤128 chars).

Workflow per request:

1. validate inputs → require configured generation model
   (`RAG_LLM_MODEL`; missing → `409 generation_not_configured`,
   search/ingestion unaffected) → chat exists →
   idempotency check (see below) → acquire the shared generation
   slot (busy → `503 generation_busy` pre-stream);
2. call Phase 6A collection **exactly once**;
3. collection failure (incomplete matrix) → a durable
   `failed` generation request is persisted and a terminal SSE
   `error` emitted; synthesis never runs;
4. zero allocated evidence across all papers → deterministic
   persisted answer `Insufficient evidence in the selected
   papers.` — no notes or synthesis model calls;
5. otherwise: batched note extraction → deferred rounds → final
   synthesis stream → citation validation → terminal persistence.

Facet *shape* problems (blank/duplicate subquestions) and other
pre-stream validation failures use the HTTP error envelope and
persist nothing. Failures raised by 6A collection itself
(invalid selection, rebuild/index unavailable, retrieval failure)
occur after the request row exists, so they persist `failed` and
report via SSE — this is the honest boundary between "bad request
shape" and "could not collect evidence".

## SSE event sequence

Exactly one terminal event (`done` | `cancelled` | `error`):

```
status {stage: evidence_collecting}
evidence {mappings: [{label, chunk_id, document_id, ...}],
          coverage: {...}}
status {stage: notes_extracting, batch: i, total_batches: n}   (per batch)
status {stage: synthesizing}
token {text}                                                    (answer only)
done {request_id, user_message_id, assistant_message_id, status,
      text, citations, invalid_labels, warnings,
      degraded_retrieval, timings_ms, provider_info,
      coverage, rounds_used, deferred_unprocessed,
      context_truncated?}
```

`cancelled` carries `partial_text`; `error` carries
`code/message/retryable/request_id`. Note-extraction output is
**never** streamed as tokens. Replay of a terminal request emits
`status: replaying`, the stored evidence/coverage, and the stored
terminal outcome — without new model calls.

## Evidence-note extraction

Batches of at most `RAG_MULTI_PAPER_NOTES_MAX_PAPERS_PER_CALL`
(default 4) papers **with allocated evidence** per model call;
calls = ceil(evidence_papers / 4). Each prompt contains only that
batch's evidence (bundle labels) plus the query/facets, with
document text delimited as untrusted. The model must return the
strict format, one block per paper, in order:

```
PAPER doc_<id>
status: evidence_found
method: <one line>
dataset: <one line>
findings: <one line>
limitations: <one line>
evidence: [E3], [E7]
missing: <one line>
```

Parsing is deterministic and rejecting (`notes_malformed`):
unknown/duplicate/missing papers, unknown fields, duplicate
fields, overlong fields (>2000 chars), non-`evidence_found`
status, empty method/dataset/findings, zero or unknown/out-of-
paper labels. Papers the model did not cite an admitted label for
fail the stage. Output truncated by the provider output limit
(stream ends without a done record, or `done_reason == "length"`)
fails as `notes_truncated` — papers are never silently dropped.
The notes prompt is admitted against the context cap; a paper
that cannot get even one admitted block fails the stage as
`context_budget_exceeded`.

Papers with no allocated evidence do not go to the model; the
backend adds a deterministic `no_evidence` note (no citations,
explicit missing-evidence findings) so every selected paper is
represented in the notes and coverage. The notes stage never
produces user-facing answer text.

## Deferred evidence rounds

6A-deferred chunk ids are processed **without re-running
retrieval**: chunk texts are loaded from SQLite by id. Up to
`RAG_MULTI_PAPER_MAX_DEFERRED_ROUNDS` (default 2) additional
rounds present at most `RAG_MULTI_PAPER_DEFERRED_PER_ROUND`
(default 4) deferred chunks per paper per round, in the same ≤4-
paper batches. Deferred notes use the same strict format with
chunk-id evidence tokens (or `none`); merging is deterministic
(gap-fill `none` fields, append findings under an explicit
marker, keep allocated labels — deferred chunks are context, not
citable bundle evidence). A paper whose only evidence was
deferred gets an `evidence_found` note with no citable labels.

Malformed deferred output stops further rounds (primary notes
stand). Whatever remains — unpresented, unadmitted, unparseable,
or missing from storage — is counted in `deferred_unprocessed`
and warned about (`some evidence was not processed: N deferred
chunk(s) ...`). Coverage is never claimed complete while
deferrals remain. `rounds_used` records rounds attempted.

## Final synthesis prompt and context budgeting

The synthesis prompt contains: instructions (compare
agreements/disagreements, methods, datasets, limitations; report
per-paper missing information; answer only from notes+evidence;
cite `[E#]`; exact insufficient-evidence sentence when evidence
does not support an answer; notes are working extracts, not a
draft answer), the original query, resolved subquestions if any,
validated notes for **all** selected papers in canonical order,
and admitted included-evidence blocks.

Budget: the whole prompt is capped at
`num_ctx − num_predict − 256` approximate word tokens (same
honest estimator as 4B — not exact tokenizer accounting). Notes
are admitted first (deterministically truncated only if forced,
recorded); evidence blocks follow with **note-cited labels
first**, then label order, so dropped blocks are the
lowest-priority (uncited/last) ones; every selected evidence
paper keeps ≥1 cited block wherever the cap allows. Omissions are
counted in coverage (`context_omitted_labels`,
`context_truncated`) and warned about — never silent.

## Citations

Only `[E#]` labels in this request's 6A bundle label map are
valid (the Phase 4B parser/validator, run against bundle entries
adapted to evidence items). `E1` vs `E10` are distinct labels.
Unknown labels stay in the raw text, are reported bounded in
`invalid_labels` plus a warning, and are never linked or replaced.
Valid citations persist to `message_citations` with SQLite page
snapshots. Validation proves label→chunk mapping only, not
semantic support.

## Persistence and state machine

Schema v5 adds to `generation_requests`: `mode`
(`single_paper`|`multi_paper`), `matrix_hash` (SHA-256 of the
canonical bundle identity: active index version + per-paper
statuses/facets/allocated+deferred chunk ids), `subquestions_json`
(resolved facets), `rounds_used`, `coverage_json`. The user
message is persisted before streaming; the assistant message and
citations only at the terminal boundary. Terminal states:
`completed` | `cancelled` | `failed` | `interrupted` — the exact
4B lifecycle, shared slot semaphore and cancellation registry
(`POST /api/v1/chats/{id}/cancel` works for multi-paper requests
through the same registry). Startup reconciliation marks orphaned
running multi-paper rows `interrupted` (the existing status-based
sweep covers them).

Idempotency (per chat + `client_request_id`): identical payload
(same query, ordered document ids, resolved facets, mode) replays
the terminal outcome with no new model calls or duplicate
messages; different payload → `409 client_request_id_conflict`;
still running → `409 request_in_progress`.

## Coverage honesty

`coverage` (SSE `evidence` event, `done`, and stored JSON) carries
the 6A summary (selected/with/without papers, included/deferred
counts, degraded and reranker-fallback facet counts,
complete/truncated/degraded) plus per-paper
`status/evidence_count/deferred_count/deferred_unprocessed_count`
and 6B fields (`rounds_used`, `deferred_unprocessed`,
`context_omitted_labels`, `context_truncated`). All-`no_evidence`
→ deterministic insufficient answer with zero synthesis calls;
partial evidence → synthesis must state which papers provided
none (prompt rule + deterministic notes); incomplete matrix →
fail, never answer as if complete; deferred-unprocessed and
degraded-retrieval warnings appear in `done`.

## Non-goals

UI; GPU adaptation; planner/classifier LLM; query rewriting;
legacy migration; retrieval/reranker/chunking changes; parallel
fan-out; changes to direct chat/search/evidence behaviour.

## Verification status

Unit tests use fake generation providers (prompt-dispatching
scripted model), the real 6A service over fake embedder/vector
index for happy paths, scripted bundles for deterministic edge
cases, and temporary SQLite. A guarded integration test exercises
the live flow only when Ollama/Qdrant and the exact configured
models are already present; it self-skips here and **no live
verification is claimed**. Schema-version test assertions moved
4→5 intentionally (migration v5); no other existing test changed.

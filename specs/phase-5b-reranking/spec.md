# Phase 5B — Optional local cross-encoder reranking with explicit RRF fallback

## Purpose

Add one **optional, off-by-default** stage after RRF fusion and
authoritative SQLite revalidation: bounded top-N candidate
selection → local cross-encoder scoring → deterministic reranked
ordering. Reranking can only reorder already-revalidated
candidates; every failure falls back explicitly to the Phase 4A
RRF order. The Phase 5A harness measures A/B impact; no ranking
behaviour changes unless an operator opts in.

## Flow

```
dense + lexical legs → RRF fusion → SQLite revalidation (scope,
index version, readiness) → top-N (RAG_RERANK_CANDIDATES)
→ cross-encoder scores (child chunk texts, batched)
→ deterministic reorder (-score, RRF index, chunk_id)
→ RRF tail unchanged → parent-aware evidence (unchanged)
```

## Configuration (conservative CPU defaults)

- `RAG_RERANKER_ENABLED` default **false** (opt-in). The pre-5B
  default `true` was inert (nothing consumed the flag); activating
  it by default would have degraded every search on machines
  without the runtime/model, so the default flip is deliberate.
- `RAG_RERANKER_MODEL` default `BAAI/bge-reranker-v2-m3`
  (pre-existing field).
- `RAG_RERANK_CANDIDATES` default 20, must be > 0 (pre-existing).
- `RAG_RERANK_BATCH_SIZE` default 16, validated 1..1024.

## Provider

`RerankerProvider` protocol (`providers/base.py`):
`is_available()` (cheap, side-effect free), `score(query, texts)`
→ one finite float per text, in order.

`LocalCrossEncoderReranker` (`providers/reranking.py`):
sentence-transformers backed, lazy model load on first `score()`
only. Construction/`is_available()` never import the heavy runtime
and never download. Enabling reranking on a user machine may let
the library fetch the configured model on first use — explicit
operator opt-in; nothing in this repo/sandbox downloads models.

## Fallback semantics (explicit, never silent)

Enabled reranking that cannot run — no provider wired, provider
unavailable, provider exception, wrong-length or non-finite
scores — returns the exact RRF order with `degraded=true` and a
bounded `rerank_error`. Applied runs record `rerank_applied`,
`rerank_candidates`, per-evidence `rerank_score`, and `rerank`
timing. Disabled reranking is a pure no-op (provider never called;
evidence identical to Phase 4A).

## API / health

Search responses gain additive fields (defaults preserve shape):
`rerank_applied`, `rerank_candidates`, `rerank_error` at top
level; `rerank_score` per evidence item; `rerank` in `timing_ms`.
Readiness gains a `reranking` capability
(`not_configured`/`ready`/`unavailable`) that never gates overall
readiness and never loads the model.

## Evaluation (A/B)

Phase 5A harness extended, not redesigned:

- Retrieval config in reports includes reranking keys **only when
  enabled** (absence = disabled/legacy), so the committed 5A smoke
  baseline stays comparable with new disabled runs — it is not
  modified.
- Per-query diagnostics gain rerank fields; summary gains
  `rerank_applied_query_count` / `rerank_fallback_query_count`.
- Fakes mode `--rerank` enables a deterministic fake overlap
  scorer for sandbox A/B (mechanics only). `sqlite`/`live` modes
  use `RAG_RERANKER_ENABLED` from the environment.
- A/B comparisons are **incomparable by design** (config differs);
  the verdict names the diff fields while deltas and per-query
  improved/regressed lists remain available for inspection.

## Non-goals

No GPU reranking/offloading, query rewriting, multi-paper
reasoning, UI, prompt/generation changes, production ranking
changes when disabled, or legacy migration. No model downloads in
this repo's tests/sandbox.

## Verification

Unit tests: config defaults/bounds/env, provider unavailable
path, service no-op/tie-break/top-N bound/fallback matrix
(exception, unavailable, unwired, malformed scores), health
capability states, CLI A/B + incomparable comparison, fixture
determinism. Real local-model scoring remains **unverified** in
this sandbox (no package/model; installs/downloads out of scope);
fake-provider results are not presented as reranker quality.

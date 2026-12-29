# Phase 6A — Bounded multi-paper evidence collection

## Purpose

Collect a deterministic, labelled evidence bundle across an
**explicitly selected** set of papers, without generating anything.
This is the foundation for later multi-paper reasoning (6B+):
structured evidence first, synthesis later. 6A is read-only — no
LLM calls, no chats, no generation requests, no UI, no GPU work.

## Endpoint

`POST /api/v1/reasoning/evidence`

Request (strict schema, unknown fields rejected):

```json
{
  "query": "How does X affect Y?",
  "document_ids": ["<paper-id-1>", "<paper-id-2>"],
  "subquestions": ["facet one", "facet two"],
  "per_paper_limit": 4
}
```

- `query` — original caller query, retained as metadata. Required,
  1–2000 chars after trimming.
- `document_ids` — **required, ordered, never empty**. 2–12 papers
  (server-configurable within that envelope). Caller order is the
  canonical paper order (positions 1..N). Duplicates, blank or
  oversized identifiers are rejected. An empty selection is a
  validation error — it never broadens retrieval to the whole
  library. There is no whole-library mode.
- `subquestions` — optional caller-supplied facets, max 3, each
  1–1000 chars, distinct after normalization (trim, collapse
  whitespace, casefold). When absent, the original `query` is the
  single facet. Facets are used verbatim: **no LLM rewriting or
  decomposition**.
- `per_paper_limit` — optional, must be within the server bound
  (`RAG_MULTI_PAPER_PER_PAPER_LIMIT`, default 4).

No candidate counts, model names, collection names, or other
retrieval overrides are accepted. `RAG_LLM_MODEL` is not required.

## Bounds (server configuration)

| Setting | Env | Default |
|---|---|---|
| min papers | `RAG_MULTI_PAPER_MIN_PAPERS` | 2 |
| max papers | `RAG_MULTI_PAPER_MAX_PAPERS` | 12 |
| max subquestions | `RAG_MULTI_PAPER_MAX_SUBQUESTIONS` | 3 |
| max paper×facet tasks | `RAG_MULTI_PAPER_MAX_TASKS` | 36 |
| per-paper evidence limit | `RAG_MULTI_PAPER_PER_PAPER_LIMIT` | 4 |
| total evidence limit | `RAG_MULTI_PAPER_TOTAL_LIMIT` | 36 |
| fan-out concurrency | `RAG_MULTI_PAPER_CONCURRENCY` | 1 |

Fan-out is **sequential** (concurrency bound 1 enforced by design;
the setting is validated 1–4 but execution is sequential in 6A
regardless). CPU only; no generation semaphore is acquired.

## Prevalidation (before any retrieval)

Through authoritative SQLite, for every selected paper, in caller
order:

1. document exists (`not_found` otherwise);
2. status is `ready` (`not_ready`, with the actual status named);
3. document `index_version` equals the active index manifest
   (`stale_index`, rebuild required);
4. document has ≥1 child chunk in the active index version
   (`no_chunks`).

If there is no active index manifest at all, the request fails
`503 index_unavailable` before paper checks. Any non-eligible paper
fails the whole request: `422 invalid_selection` with bounded
per-paper statuses for **all** selected papers
(`ok`/`not_found`/`not_ready`/`stale_index`/`no_chunks`). Nothing is
silently omitted, no partial fan-out starts, and nothing is
mutated. Error details contain no absolute paths, stack traces, or
raw provider payloads.

## Collection

For each facet, for each paper (facet-major order), the existing
`RetrievalService.search` is called **once with that single paper
as scope** — never self-HTTP, never parallel. The active-index and
component checks, dense+lexical legs, RRF fusion, SQLite
revalidation, parent-aware evidence expansion, and the configured
reranker behaviour (5B: unchanged, never implicitly enabled) all
apply exactly as in direct search. Only the per-paper limit is
passed as an extra bound (`limit=`, clamped by the service as
usual).

Hits are revalidated again against SQLite: an item whose
`document_id` differs from the scoped paper, or whose `chunk_id`
is not an active-index child chunk of that paper, is dropped and
counted (`dropped_count`), never trusted. A request-scoped cache
keyed by (paper, facet) avoids duplicate identical tasks; it is
never shared across requests.

Per paper, items are deduplicated by `chunk_id` (the stable
identity; search response labels are not). The first occurrence in
canonical facet order wins slot and diagnostics; all facet
associations are retained. Parent expansion follows the existing
evidence builder rules and creates no new relevant children.
Evidence is never merged across papers.

## Fair budgeting and labels

Allocation is round-robin: depth 0 gives every paper its best
remaining block in canonical order, then depth 1, and so on,
respecting the per-paper and total limits. Raw scores from
separately scoped searches are never compared across papers, so
fairness comes from rotation, not cross-paper score ranking.

Labels `E1…En` are assigned **only after allocation**, in
canonical paper order then allocated order — unique, one per
chunk, deterministic (identical requests yield identical labels).
They are bundle-scoped response IDs only: not persisted, not chat
citations. Every allocated and deferred entry carries the explicit
`label → chunk_id → document_id` mapping (deferred entries carry
`chunk_id → document_id` and their facet associations).

Every deduplicated candidate that does not fit the budget is
reported in `deferred` with reason `not_allocated` (chunk IDs,
counts, facet associations) and the bundle is marked
`truncated: true`. Deferred evidence is visible input for a later
synthesis stage; it is not silently dropped.

## Coverage semantics

Per (paper, facet): `evidence_found` / `no_evidence` /
`retrieval_error`. Per paper: `evidence_found` / `no_evidence` /
`retrieval_error` / `budget_deferred` (candidates existed but the
budget allocated none).

- `no_evidence` means "none retrieved by this configuration and
  scope" — never "the paper lacks the answer".
- `retrieval_error` is never converted to `no_evidence`. Any facet
  infrastructure failure fails the whole request instead of
  returning a partial matrix: `409 rebuild_required`,
  `503 index_unavailable`, or `503 retrieval_unavailable`, each
  with bounded `per_paper_errors` (document, facet index, code,
  bounded message). A returned bundle is therefore always
  collection-complete (`summary.complete: true`); `truncated`
  separately flags budget deferral. This deliberately prefers an
  actionable failure over a partial bundle a synthesis stage might
  mistake for complete evidence.
- Degradation is preserved alongside evidence: facet `degraded`,
  reranker fallback (`rerank_error` with RRF order kept) counted
  distinctly from dense/lexical degradation in the summary.
- An empty-but-legitimate collection (papers eligible, nothing
  retrieved) returns `200` with an empty evidence list, every paper
  present as `no_evidence`, and `complete: true`.

Summary counts: `selected_paper_count`, `papers_with_evidence`,
`papers_without_evidence` (papers with zero allocated evidence and
no retrieval error: `no_evidence` + `budget_deferred`),
`papers_with_retrieval_errors`, `included_evidence_count`,
`deferred_evidence_count`, `degraded_facet_count`,
`rerank_applied_count`, `rerank_fallback_count`, plus
`complete`/`truncated`/`degraded` flags. The bundle never claims
to contain all relevant evidence.

## Response shape

`query`, `facets`, `papers[]` (matrix rows with title/filename/
origin, canonical position, per-facet coverage, evidence/deferred
chunk IDs, errors), `evidence[]` (allocated entries in label
order with section, 1-based page range, exact child or
parent-expanded text per existing rules, text kind, and
per-occurrence dense/lexical/reranker diagnostics),
`deferred[]`, `summary`, safe `active_index_version`,
`reranking_enabled`, and bounded `timings`
(prevalidation/fanout/allocation/total ms).

## Non-goals

Answer generation or synthesis; LLM query decomposition or
rewriting; chat/message/citation persistence; UI; GPU/reranker
changes; parallel fan-out; cross-request caching; legacy app
migration. Direct `POST /api/v1/search`, generation, streaming,
and citation validation are unchanged.

## Verification status

Unit tests (`tests/unit/test_multi_paper_evidence.py`) use fake
providers, a scripted retrieval stub, and temporary SQLite —
including one end-to-end test through the real `RetrievalService`
with fake embedder/vector index. The three-paper fixture is
**synthetic machinery testing only**; it makes no retrieval-quality
claims. No live Ollama/Qdrant/reranker verification is claimed by
6A (none was available in the sandbox; skipped integration tests
remain skipped, never verification).

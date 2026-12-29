# Phase 6A plan — bounded multi-paper evidence collection

## Approach

1. **Configuration** (`ragbot/config.py`): eight new
   `multi_paper_*` settings with env parsing
   (`RAG_MULTI_PAPER_*`), positive-int validation, `min <= max`
   papers invariant, and concurrency validated 1–4. Defaults
   2/12/3/36/4/36/1.

2. **Service + contract** (`ragbot/reasoning/evidence.py`):
   - `EvidenceRequest` (strict, `extra="forbid"`, structural caps)
     and the response models (`CollectionResponse` and rows).
   - `EvidenceCollectionError` carrying status/code/hint plus
     optional per-paper selection statuses or per-paper errors —
     mapped to the standard envelope in `main.py`, mirroring the
     search/chat error pattern.
   - `MultiPaperEvidenceService.collect()` pipeline:
     resolve facets → resolve selection → task-cap check →
     per-paper limit resolution → SQLite prevalidation (active
     manifest, ready status, index version, active child chunks)
     → sequential scoped fan-out via `RetrievalService.search`
     with a request-scoped (paper, facet) cache → per-paper
     `chunk_id` dedup retaining facet associations → infra-failure
     gate (`rebuild_required`/`index_unavailable`/generic →
     whole-request failure with bounded per-paper errors) →
     round-robin allocation → post-allocation `E1…En` labelling →
     summary/timings assembly.

3. **API** (`ragbot/api/reasoning.py`): thin router,
   `POST /api/v1/reasoning/evidence`, dependency reads
   `app.state.multi_paper_evidence_service` (503
   `service_not_ready` during startup), mirroring search.

4. **Wiring** (`ragbot/main.py`): lifespan constructs the service
   from the same `Database`/`Settings`/`RetrievalService`;
   teardown and initial state set it to `None`; exception handler
   serializes bounded details; router included. No readiness
   dependency added — liveness/readiness semantics unchanged.

## Key decisions

- **Fail whole request on facet infrastructure errors** rather
  than returning partial matrices: a partial bundle risks being
  consumed as complete evidence downstream. Degraded-but-successful
  facets (e.g. reranker fallback) still return evidence with flags.
- **Facet-major fan-out order** with per-paper insertion-ordered
  dedup: first occurrence in canonical facet order wins; facet
  associations accumulate.
- **Round-robin by depth in canonical paper order**, bounded by
  per-paper and total limits; labels assigned afterwards in paper
  order. Scores are never compared across scopes.
- **Double revalidation**: scoped-service revalidation plus a
  service-level scope/active-chunk check (`dropped_count`) before
  collection — defense in depth at zero extra query cost (valid
  child ID sets are computed during prevalidation).

## Testing

`tests/unit/test_multi_paper_evidence.py` (32 tests): request/
scope validation, prevalidation matrix (unknown/queued/failed/
stale/no-chunks/no-active-index, no fan-out after invalid
selection), stub-scripted collection (dedup across facets, budget
deferral visibility, `budget_deferred` paper state, empty
complete matrix, sequential execution, determinism, E-labels past
E9, scope/stale drop), error propagation (rebuild/index/generic,
bounded messages without paths), degradation + reranker-fallback
propagation, read-only table-count invariance (no chats/messages/
generation requests created), and one real-`RetrievalService`
test with fake embedder/vector index. No existing test needed
changes; direct search behaviour is untouched (full suite green).

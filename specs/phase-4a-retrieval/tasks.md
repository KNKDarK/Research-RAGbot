# Phase 4A tasks

- [x] Preflight: Phase 3 commit verified, battery green before changes;
      live Ollama/Qdrant probed (unreachable in sandbox — fakes used,
      live compatibility recorded as unverified)
- [x] Config: `RAG_RRF_RANK_CONSTANT` (60), `RAG_RETRIEVAL_MAX_RESULTS`
      (25, ≤100 validated)
- [x] Migration v3: external-content FTS5 `chunks_fts` over
      `chunks.text`, rebuild backfill, insert/delete/update-text sync
      triggers, `idx_chunks_index_version`; Phase 3 data + FK integrity
      preserved; no Qdrant contact
- [x] `fts5_available` capability probe (explicit, no silent fallback)
- [x] Qdrant provider: `search_points` server-side search with
      document/origin payload filters + `ScoredPoint` (protocol + client)
- [x] Repository: `get_parent_section`, bounded `get_chunks_by_ids`,
      `lexical_search` (ready + active-version enforced in SQL)
- [x] Evidence: parent expansion/dedupe, E-labels mapped to chunk ids,
      word-token budget with recorded truncation/skip, oversized-parent
      child fallback, no fabricated metadata
- [x] RetrievalService: request validation → active-manifest/fingerprint
      checks (`index_unavailable`/`rebuild_required`) → dense leg
      (alias + finite/dimension validation) → lexical leg (safe FTS5
      quoting) → RRF fusion (k=60, chunk_id tiebreak) → SQLite
      revalidation → evidence; degraded modes explicit; read-only
- [x] API: `POST /api/v1/search` typed request/response, standard error
      envelope with specific codes; lifespan wiring; readiness
      `retrieval` dependency (FTS5 capability)
- [x] Tests: FTS5 migration/backfill/triggers; unsafe-query quoting;
      provider search shapes; vector validation; filters on both legs;
      revalidation excluding non-ready; dense-only/lexical-only/overlap;
      RRF tiebreak determinism; parent dedupe; budget enforcement;
      API validation + structured dependency errors; no-LLM-model
      search; read-only guarantees; opt-in integration tests
- [x] Full battery: pytest, Ruff check+format, Mypy (clean)
- [x] Docs: this spec tree, backend/README Phase 4A, root README status,
      .env.example Phase 4A variables
- [ ] Later phases: LLM generation with citations (4B), chat/streaming,
      reranking, UI (real Ollama/Qdrant verification happens on the
      user's machine via the documented commands + integration tests)

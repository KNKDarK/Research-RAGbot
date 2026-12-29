# Phase 4A plan — hybrid retrieval + parent-aware evidence

## Preflight

- Baseline battery at Phase 3 commit `c291eac` green (248 passed,
  3 skipped; Ruff/format clean; Mypy clean).
- Live Ollama/Qdrant probed: **unreachable in the dev sandbox**
  (closed loopback ports). Work proceeded with fakes + real SQLite
  FTS5; live-server compatibility is covered by opt-in integration
  tests and listed as unverified until run on a machine with the
  services up (see README manual commands).
- Sandbox SQLite confirmed to include FTS5 (`ENABLE_FTS5`).

## Order of implementation

1. **Config** (`config.py`): `rrf_rank_constant=60`,
   `retrieval_max_results=25` (validated > 0 and ≤ 100). Existing
   Phase 1 candidate settings reused unchanged.
2. **Migration v3** (`storage/migrations.py`): external-content FTS5
   `chunks_fts` + rebuild backfill + AI/AD/AU triggers +
   `idx_chunks_index_version`. Append-only; no Qdrant contact.
3. **Capability probe** (`storage/database.py`): `fts5_available()`.
4. **Qdrant search** (`providers/qdrant.py`): `ScoredPoint` +
   `search_points` (server-side, payload filters, strict hit
   validation) on the protocol; exported via `providers/__init__`.
5. **Repository** (`storage/documents.py`): `get_parent_section`,
   bounded `get_chunks_by_ids`, `lexical_search` (SQL-enforced
   ready + index_version + scope; BM25 order, rowid tiebreak).
6. **Evidence** (`retrieval/evidence.py`): `CandidateInput` →
   `EvidenceItem`/`EvidenceBundle`; parent expansion + dedupe;
   word-token budget with recorded truncation/skip; honest
   `word-token-v1` strategy label.
7. **Service** (`retrieval/service.py`): request validation → active
   manifest + fingerprint check → dense leg (alias validation,
   query-vector validation, degraded capture) → lexical leg (safe
   quoting) → RRF fusion (chunk_id tiebreak) → SQLite revalidation
   → evidence build. Structured errors `index_unavailable` /
   `rebuild_required`.
8. **API** (`api/search.py`): typed `POST /api/v1/search`; errors via
   `SearchApiError` handled in `main.py` into the standard envelope
   with specific codes. Lifespan builds the service with the same
   provider clients as indexing (no `RAG_LLM_MODEL` needed).
9. **Readiness** (`api/health.py`): `retrieval` dependency from the
   FTS5 probe; overall readiness unchanged (SQLite-based).
10. **Tests**: FTS5 migration/backfill/trigger sync at SQL level;
    service matrix (filters both legs, revalidation exclusion,
    degraded legs, vector validation, alias drift, config mismatch,
    RRF tiebreak, parent dedupe, budget paths, read-only);
    provider search request/response shapes; API validation +
    structured errors; config bounds; opt-in integration (real
    FTS5 temp DB always runnable, real Qdrant search + real
    end-to-end only when services reachable). Existing tests updated
    only where schema v3 legitimately changed expectations
    (schema_version 2 → 3, migration list, bad-migration version).
11. **Docs**: `backend/.env.example`, this spec tree, backend README
    Phase 4A, root README status line.

## Verification status

- Unit: fakes for Ollama/Qdrant (deterministic vectors, in-memory
  cosine search honoring the real client's filter semantics); FTS5
  against real temp SQLite.
- Integration (skipped without servers): real Qdrant search over an
  isolated temp collection; real end-to-end import→index→search
  gated on reachable Ollama **and** Qdrant **and** the embedding
  model already installed (never pulled). The e2e test uses a
  unique alias so it cannot disturb a developer's real index.
- **Unverified in the sandbox**: real Qdrant `points/search` wire
  shapes and real BGE-M3 query embedding (services unreachable).
  Manual commands are documented in `backend/README.md`.

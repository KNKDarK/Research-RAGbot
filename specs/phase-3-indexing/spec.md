# Phase 3 — BGE-M3 embeddings, durable Qdrant indexing, versioned activation

## Purpose

A parsed document becomes `ready` (searchable) **only after** its
child-chunk vectors are verifiably present in the active Qdrant
collection and the matching SQLite state is consistent:
`awaiting_indexing → embedding → indexing → ready`.

## Design decision: resume the same job

The Phase 2 `ingest` job parks at `awaiting_indexing` (a visible,
non-terminal state — parsing is never "fully complete" while indexing
is unaccounted). Phase 3 claims that **same job** under a lease
(`IngestionJobRepository.claim_next_indexing_job`) and walks it
`awaiting_indexing → embedding → indexing → succeeded`; the document
mirrors to `ready`. No new job kind and **no schema migration** were
needed: `index_manifests` already carries version/collection/
dimension/counts/status, and fingerprint components + alias +
validation go into its `metadata_json`. This is the smallest design
consistent with the Phase 1/2 repositories.

## Fingerprint (index version identity)

`index_version = "idx-" + sha256(canonical JSON)[:16]` over:

- embedding provider + exact configured model (`RAG_EMBED_MODEL`)
- discovered vector dimension (probed once via the embedder at
  activation/rebuild; **never hard-coded** — BGE-M3 is 1024 today but
  the code must survive a model swap)
- distance metric: `cosine` (explicit constant)
- input serialization (`verbatim-text-v1`: chunk text sent exactly,
  no added prefix) and normalization (`none-provider-returned-v1`:
  vectors used as returned, never renormalized)
- parser versions (TXT/Markdown/PyMuPDF), chunker version, tokenizer
  strategy (`word-token-v1` — the Phase 2 word-token approximation,
  unchanged and recorded honestly; sizes 350/50/1200 from settings)
- Qdrant payload schema version (`v1`)

Collection name: `ragbot-<index_version>`; public alias from
`RAG_QDRANT_COLLECTION_ALIAS` (default `ragbot_chunks`). Mismatched
configuration **fails** with a rebuild-required error and writes
nothing into the active collection. Legacy Nomic/ChromaDB vectors are
never read or reused.

## Indexing protocol (per document)

1. Verify: document parked at `awaiting_indexing`, original file
   present, parents+chunks complete, no blank chunk text.
2. Pre-flight (providers reachable + active manifest compatible).
   Transient unavailability here **defers**: lease released, document
   stays parked, next pass retries. This is the only deferral
   boundary — the API and parsing are unaffected meanwhile.
3. `embedding`: embed child chunks in bounded batches
   (`RAG_EMBEDDING_BATCH_SIZE`); validate count, finiteness,
   consistency, and dimension == manifest dimension (a dimension
   change mid-operation aborts). Heartbeat between batches.
4. `indexing`: upsert in bounded batches (`RAG_QDRANT_UPSERT_BATCH_SIZE`,
   `wait=true`) with deterministic point ids
   `uuid5("ragbot-point:<index_version>:<chunk_id>")` and metadata-only
   payloads (chunk/document/parent/collection ids, origin, page range,
   embedding model, index version — **never chunk text**).
5. Verify exact Qdrant count for (document, index version) ==
   chunk count. Only then, atomically in SQLite: stamp
   `embedding_model`/`index_version` on document+chunks and move to
   `ready`; job → `succeeded`.

Failure protocol (no SQLite↔Qdrant distributed transaction):

- Qdrant success + SQLite failure → orphaned vectors, document
  failed (never falsely ready); retry re-upserts the same point ids
  and converges with no duplicates.
- Mid-operation provider/validation failure → job+document failed
  with the actionable message; worker continues. Retry is the
  existing path: `failed → queued` (both), re-parse (idempotent),
  re-park, re-index.
- Crash mid-indexing → stale-lease recovery requeues the job; the
  parsing worker resets the mid-`embedding`/`indexing` document
  (fail-with-reason → queued → re-parse) and indexing resumes.
- Same document can never be indexed concurrently (one active job
  per document in schema + transactional claim).

## Initial activation

Idempotent and crash-safe: probe dimension → ensure versioned
collection (create if absent; refuse to overwrite an incompatible
existing one) + payload indexes → get-or-create `building` manifest →
**atomic alias switch** (one Qdrant alias-action list) → activate
manifest in SQLite. A crash between alias and SQLite leaves a
`building` manifest owning the alias; `reconcile_pending_activation`
(at worker startup and every ensure) completes it. Triggered by the
indexing worker on first use (when providers are reachable) or
explicitly via `python -m ragbot.index_admin activate`. Missing
providers → defer, nothing created.

## Explicit rebuild (maintenance mode)

`python -m ragbot.index_admin rebuild`:

1. Refusals first, without writes: no active manifest; missing active
   fingerprint components; **re-chunking components changed**
   (parser/chunker/tokenizer/chunk sizes) → refuse (re-embedding
   cannot change chunk text; re-import instead); chunks from stale
   chunker/unknown parser → refuse; fingerprint unchanged → refuse.
2. Maintenance mode on (indexing claims refused; parsing/imports
   continue) → snapshot ready documents → build **separate staging
   collection** from the fingerprint (re-embed existing chunks with
   the target config; dimension probed) → validate exact total +
   per-document counts → persist counts/validation + an
   `activation_pending` marker in the staging manifest →
   **atomic alias switch** → activate manifest (retires previous) →
   restamp ready documents/chunks → clear marker + maintenance.
3. Failure before the alias switch: staging manifest marked `failed`
   (resumable — rerun reopens it), maintenance cleared, **previous
   active index keeps serving untouched**.
4. Crash after the alias switch: maintenance stays on; reconcile
   (worker startup / ensure) finishes activation + restamp + clears
   marker/maintenance. Old collection is **retained** (retired
   manifest); nothing in application code deletes collections.

Tested crash boundaries: before alias switch (failure preserves old
active), after alias switch (reconcile activates), after activation
before restamp (reconcile restamps). A crash *during* the alias HTTP
call itself is safe by Qdrant atomicity (all-or-nothing), but a
response lost after the server applied it yields the reconcile path
above — covered by the same detection.

## Readiness + ops visibility

`GET /api/v1/health` stays pure liveness (no probes).
`GET /api/v1/health/ready` probes Ollama/Qdrant live (2s budget) and
reports per-dependency states: `ready | unavailable |
not_configured | not_initialized | rebuild_required` for the `index`
capability (no active manifest → `not_initialized`; active without
dimension → `not_configured`; provider down → `unavailable`;
fingerprint conflict → `rebuild_required`; alias drift/pending
activation → `unavailable` with detail). Overall readiness remains
SQLite-based: degraded indexing never blocks import/status APIs.
`GET /api/v1/index/status` and `index_admin status` expose active
version/collection/alias, model, dimension, measured counts,
`config_matches`, `rebuild_required`, pending activation, and Qdrant
reachability. No query/chat endpoint (later phases).

## Verification status (honest boundaries)

- **Unit-tested** with fake providers: embedding batching/validation,
  Qdrant request shapes/payload (no text), deterministic ids,
  fingerprint stability/sensitivity, activation, full
  awaiting→ready chain, every failure mode above, lease exclusion,
  crash recovery chains, rebuild happy/failure/refusal paths,
  health/ops states, CLI subprocess behaviour.
- **Real-process smoke-tested**: API import + worker CLI behaviour
  with real services absent (parse proceeds, indexing defers,
  `index_admin status` answers) — see the phase report.
- **NOT verified here** (needs the user's machine): real
  Ollama + BGE-M3 embedding behaviour/dimension and a real Qdrant
  server round-trip. Opt-in integration tests exist
  (`tests/integration/`, marker `integration`, self-skipping); a skip
  is not verification. No models were downloaded by this phase.

## Known limitations

- Concurrent first activation is race-guarded (manifest UNIQUE +
  re-read), tested by construction, not by a true two-process race.
- A document becoming ready *during* a rebuild is impossible under
  maintenance (indexing paused), except a worker that claimed just
  before maintenance flipped — it then fails with a mismatch and
  converges on retry after the rebuild.
- Rebuild validates staging counts exactly; orphan points from a
  doc deleted between a failed build and its resume refuse activation
  loudly (delete the staging collection explicitly and rerun).
- Manifest `document_count`/`vector_count` are activation-time
  snapshots; live counts come from the ops endpoint.
- Re-chunking configuration changes require re-import (documented
  refusal), by design.

## Deviation recorded

`docs/implementation/phase-0-audit.md` does not exist in this
repository; Phase 3 was derived from the README target architecture
and the inspected Phase 1/2 code. No audit content is invented.

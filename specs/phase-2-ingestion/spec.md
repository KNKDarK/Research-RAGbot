# Phase 2 — Durable document import, parsing, parent/child chunking

## Purpose

Documents can be imported, durably stored, parsed into structured
blocks, and chunked into parent/child sections persisted in SQLite —
ready for (but not yet in) a vector index. Worker and API are separate
processes; SQLite rows are the queue.

## Scope (this phase only)

- **Content-addressed file store** (`storage/files.py`): validates the
  original filename (traversal/control chars rejected, never silently
  sanitized) and extension (`.pdf/.txt/.md/.markdown`); stages uploads
  to a `.tmp` area while hashing incrementally (1 MiB blocks, no
  whole-file load); finalizes with `os.replace` to
  `files/ab/cd/<sha256><ext>`; duplicates converge on the same path
  with `created=False`; temp files are removed on success and failure.
- **Import service** (`ingestion/import_service.py`): stage → dedupe by
  content hash (existing document + latest job returned, nothing new
  created) → finalize → atomically insert document + `queued` ingest
  job (`create_document_and_job`). Concurrent-duplicate race falls back
  to the winner row.
- **Parsers** (`ingestion/parser.py`): common `DocumentParser`
  protocol returning `ParsedBlock`s (page range 1-based or `None`,
  section title). TXT = one block (fails with actionable message when
  empty/whitespace/non-UTF-8). Markdown splits on ATX headings, keeping
  the heading line in the block text and the heading text as
  `section_title`. PyMuPDF produces one block per non-empty page with
  `page_start == page_end`; encrypted PDFs and PDFs with no text layer
  fail explicitly ("OCR is not available" — OCR is not implemented).
  Docling is defined as a boundary class raising
  `ParserUnavailableError` and is deliberately **not** in the default
  registry; it is reachable only by explicit name `docling`. Parser
  failures fail only the affected document/job.
- **Chunking** (`ingestion/chunking.py`): parent/child per README
  defaults (child 350 / overlap 50 / parent ~1200).
  **Tokenizer strategy (documented):** counts are *word tokens* — a
  token is a maximal run of Unicode word characters (`\w+`) or a single
  non-word, non-space character. This approximates an LLM tokenizer
  for English research text; it is never described as characters or
  model tokens. Parents are per-block slices (never spanning blocks,
  never overlapping) of ≤1200 tokens; children are windows of 350
  tokens advancing by a strictly positive stride (350−50), so overlap
  windows always terminate. Child text is sliced from the parent by
  token character offsets, preserving the source wording. Chunk and
  parent IDs are deterministic (uuid5 of document+kind+ordinal), so
  retries produce identical rows. Zero-token input fails with
  `ChunkingError`. Full text lives in SQLite only.
- **Durable jobs + leasing** (`storage/jobs.py`): `claim_next_job`
  takes the oldest claimable `queued` job inside one `BEGIN IMMEDIATE`
  transaction (owner + expiry + heartbeat); `heartbeat_job` extends
  only for the owner while active; `release_job` is owner-only;
  transitions to terminal/`queued`/`awaiting_indexing` clear the lease.
  `recover_stale_jobs` fails expired non-terminal jobs and requeues
  them (`attempts+1`) while attempts remain
  (`RAG_INGESTION_MAX_ATTEMPTS`, default 3); exhausted jobs stay
  `failed` with `metadata.last_recovery_error` recorded.
- **Worker** (`ingestion/worker.py`, CLI `python -m ragbot.worker`):
  separate from FastAPI; bounded (`run_until_idle`) or polling
  (`run_forever`, `--once` drains). Per job: recover stale leases →
  claim → heartbeat-checked advance of job+document
  `queued→parsing→chunking→awaiting_indexing` → park (lease cleared).
  Only `ingest` jobs are handled (`reindex` fails explicitly). Failed
  documents are reset `failed→queued` on a new attempt; retries reuse
  `replace_document_content` (delete+insert in one transaction) so
  they are idempotent. The document is **never** `ready`/searchable in
  this phase: `awaiting_indexing` means parsed+chunked, waiting for
  the indexing phase.
- **API** (`api/documents.py`):
  - `POST /api/v1/documents/import` (multipart `file`, `origin`,
    `collection_id`) → `201` new / `200` duplicate, with durable
    document + job and `created` flag. Unsafe names/extensions → 422.
  - `GET /api/v1/documents` (optional `collection_id`, `status`,
    `limit`), `GET /api/v1/documents/{id}`,
    `GET /api/v1/documents/{id}/jobs`, `GET /api/v1/ingestion-jobs/{id}`.
  Counts are measured from SQLite (parents/chunks persisted); there
  are no progress percentages.

## Schema migration v2 (`awaiting_indexing_and_job_leases`)

Rebuilds `documents`/`chunks`/`jobs` (with foreign keys disabled +
`legacy_alter_table`, verified by `PRAGMA foreign_key_check`):
`awaiting_indexing` status; nullable parser/chunker/embedding/index
fields on documents and nullable embedding/index on chunks (rows exist
before indexing); job lease columns (`leased_by`, `lease_expires_at`,
`heartbeat_at`); the one-active-job-per-document partial unique index
now covers `awaiting_indexing`. v1 data and citations are preserved
(test-covered).

## Explicit non-goals (later phases)

Embeddings, vector index (Qdrant), retrieval, chat generation, UI,
GPU work. The worker stops at `awaiting_indexing`.

## Configuration additions

`RAG_INGESTION_LEASE_SECONDS` (120), `RAG_INGESTION_POLL_INTERVAL_SECONDS`
(1.0, must be > 0), `RAG_INGESTION_MAX_ATTEMPTS` (3).

## Deviation recorded

The phase-0 audit referenced by the README
(`docs/implementation/phase-0-audit.md`) does not exist in this
repository (there is no `docs/` tree). Phase 2 was derived from the
README target architecture and the inspected Phase 1 code, same as
Phase 1. No audit content is invented.

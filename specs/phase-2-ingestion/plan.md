# Phase 2 plan — ingestion foundation

1. **Config**: ingestion lease seconds (120), poll interval (1.0s,
   validated > 0), max attempts (3).
2. **States**: add `awaiting_indexing` to document + job machines:
   `queued→parsing→chunking→awaiting_indexing→embedding→indexing→ready`.
3. **Domain/records**: chunk embedding/index fields become nullable
   (rows exist before indexing); job records gain lease fields.
4. **Migration v2**: rebuild documents/chunks/jobs with FKs off +
   `legacy_alter_table`, post-check `foreign_key_check`; v1 data kept.
5. **File store**: filename/extension validation, `.tmp` staging with
   incremental SHA-256, atomic `os.replace` finalize by hash, temp
   cleanup on every path, traversal-guarded `path_for`.
6. **Import service**: stage → hash-dedupe → finalize → atomic
   document+job insert; duplicate returns winner document/job.
7. **Jobs repo**: transactional claim (oldest claimable), owner-only
   heartbeat/release, lease clearing rules, stale recovery with
   attempt budget + recorded recovery error.
8. **Documents repo**: hash lookup, atomic create+job, content
   replacement (retry-safe), parent/chunk listing, measured counts.
9. **Parsers**: TXT/Markdown (heading-aware blocks), PyMuPDF
   (per-page blocks, encrypted/no-text explicit errors), Docling
   boundary (unavailable, explicit-name only). OCR explicitly out.
10. **Chunking**: word-token tokenizer (documented approximation),
    per-block parents ≤1200 tokens (no overlap), children 350/50 with
    strictly positive stride, deterministic uuid5 IDs, source-offset
    slicing; zero-token input fails.
11. **Worker**: separate process (`python -m ragbot.worker [--once]`);
    recovery → claim → heartbeat-checked queued→parsing→chunking→
    awaiting_indexing; per-document failure isolation; failed docs
    reset on new attempts; idempotent content replacement.
12. **API**: import/list/detail/document-jobs/job-status endpoints;
    measured counts only, no fake progress; works with worker stopped
    (queued work is durable); 422 for unsafe uploads, 503 when the DB
    is not initialized.
13. **Tests**: file store (hashing, dedupe, traversal, temp cleanup,
    stream failure), parsers (TXT/MD/PDF pages/blank/malformed/Docling
    boundary), chunking (determinism, overlap termination, tokenizer
    honesty, empty handling), import+worker (idempotency, failure
    isolation, retry, lease exclusivity, stale recovery + exhaustion),
    API (stopped vs running worker), config, v1→v2 preservation.

## Out of scope

Embeddings/vector index, retrieval, chat, UI, GPU. Documents stop at
`awaiting_indexing` and are never reported ready/searchable.

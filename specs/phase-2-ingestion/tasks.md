# Phase 2 tasks

- [x] Config: lease/poll/max-attempts settings with validation
- [x] States: `awaiting_indexing` in document + job machines
- [x] Domain/records: nullable chunk embedding/index; job lease fields
- [x] Migration v2 `awaiting_indexing_and_job_leases` (FK-off rebuild,
      foreign_key_check verified, v1 data preserved)
- [x] Content-addressed file store: validation, incremental hashing,
      `.tmp` staging + cleanup, hash-addressed finalize
- [x] Jobs repo: claim/heartbeat/release/recovery with attempt budget
- [x] Documents repo: hash lookup, atomic doc+job, content replacement,
      listing, measured counts
- [x] Import service: stage → dedupe → finalize → atomic insert
- [x] Parsers: TXT, Markdown headings, PyMuPDF page blocks, Docling
      boundary, explicit OCR-unavailable errors
- [x] Chunking: word-token parents/children, deterministic IDs,
      overlap termination, empty-input failure
- [x] Worker: durable queue consumption, lease heartbeats, failure
      isolation, retry resets, parks at `awaiting_indexing`
- [x] Standalone worker CLI (`python -m ragbot.worker [--once]`)
- [x] API: import/list/detail/jobs/job-status, measured counts only
- [x] Dependencies: `pymupdf`, `python-multipart` (lock refreshed)
- [x] Tests: file store, parsers, chunking, import+worker (idempotency,
      crash recovery, lease exclusivity), API, config, migration v2
- [x] Full battery: pytest, Ruff check+format, Mypy (clean)
- [x] Docs: this spec tree + `backend/README.md` Phase 2 section
- [ ] Later phases: embeddings/indexing (documents park at
      `awaiting_indexing` until then)

# Phase 3 tasks

- [x] Preflight: Phase 2 commit verified, full battery green before changes
- [x] Config: alias/timeouts/batch bounds/indexing worker settings
- [x] Ollama provider: batching, finite validation, status, identity constants
- [x] Qdrant provider: server-mode REST client (inspect/create/index/upsert/count/alias)
- [x] Repos: indexing claim, complete_indexing, restamp, counts, manifest helpers
- [x] Fingerprint: components incl. probed dimension; collection naming; point ids
- [x] Initial activation (idempotent, aliased atomically, crash-reconcilable)
- [x] IndexingService.index_document: verify→embed→upsert→verify→ready
- [x] IndexingWorker: lease claims, deferral, failure isolation, recovery
- [x] Parse-worker reset for mid-indexing crash documents
- [x] Worker CLI: both loops composed; startup recovery + reconcile
- [x] index_admin CLI: activate / rebuild / status / clear-maintenance
- [x] Rebuild: maintenance mode, staging build, count validation,
      alias switch, activation marker + restamp, re-chunk refusal,
      failed-build resume, old collection retained
- [x] Readiness: live probes + index capability states; liveness pure
- [x] Ops endpoint GET /api/v1/index/status (read-only)
- [x] docker-compose.qdrant.yml (pinned, loopback, named volume)
- [x] Tests: providers, service matrix, rebuild boundaries, API, config,
      CLI subprocess, opt-in integration (Qdrant round-trip, Ollama embed smoke)
- [x] Full battery: pytest, Ruff check+format, Mypy (clean)
- [x] Docs: this spec tree, backend/README Phase 3, root README status, .env.example
- [ ] Later phases: retrieval/query, reranking, generation, UI
      (real Ollama/Qdrant verification happens on the user's machine
      via the documented commands + integration tests)

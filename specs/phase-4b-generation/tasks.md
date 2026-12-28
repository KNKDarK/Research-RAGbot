# Phase 4B tasks

- [x] Preflight: Phase 4A commit `aee1057` verified, battery green
      before changes; repo inspected (protocols, Ollama generate,
      retrieval service, chat schema/repos, lifespan, tests)
- [x] Config: `RAG_GENERATION_TIMEOUT_SECONDS` (120, >0),
      `RAG_GENERATION_SLOTS` bounded 1..8; model never required
      outside generation
- [x] Provider protocol: `GenerationChunk` + `generate_stream`;
      non-streaming `generate` preserved
- [x] Ollama streaming: `stream=true`, exact model/options,
      JSON-lines reassembly across arbitrary byte/UTF-8 splits,
      blank lines, terminal done, typed errors, thinking isolation,
      measured-info passthrough, close on completion/error/cancel;
      no pulls, no GPU logic
- [x] Schema v4: `generation_requests` (idempotency key) +
      `messages.status`; request state machine; repositories;
      startup reconciliation to `interrupted`
- [x] Prompt builder: grounded instructions, untrusted-data
      delimiters, backend metadata only, approximate budget trim,
      standalone-question limitation documented
- [x] Citation validation: exact `[E<digits>]`, E1≠E10, dedupe,
      backend-resolved metadata, bounded invalid-label warnings,
      invalid text never a source link
- [x] GenerationService: prepare/stream split, no-evidence without
      model call, degraded warnings, cooperative cancel +
      disconnect handling, terminal-only persistence, idempotent
      replay/conflict/in-progress, busy backpressure
- [x] API: chat CRUD + messages, `POST /api/v1/chat/stream` SSE
      (accepted→evidence→generating/no_evidence→token*→done|
      cancelled|error), cancel endpoint, evidence detail endpoint;
      pre-stream HTTP envelope vs post-start SSE error events
- [x] Readiness: `generation` capability
      (not_configured/ready/unavailable/model_not_installed);
      liveness untouched; overall readiness unchanged
- [x] Tests: provider streaming matrix, prompt/citation matrix,
      service persistence states, API SSE/cancel/busy/retry,
      evidence detail, config bounds, capability states, opt-in
      integration (real streaming if model installed, isolated
      e2e); existing tests updated only for schema v4
- [x] Full battery: pytest, Ruff check+format, Mypy (clean)
- [x] Docs: this spec tree, backend/README Phase 4B (endpoints, SSE
      examples, policies, limitations, manual commands), root
      README status, .env.example generation variables
- [ ] Later phases: reranking, query rewriting/follow-ups,
      multi-paper planning, UI, GPU adaptation (real Ollama/Qdrant
      verification via documented commands + integration tests)

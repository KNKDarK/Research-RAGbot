# Phase 5A tasks — retrieval evaluation harness

- [x] Dataset format v1: strict typed loading/validation
      (unknown fields, duplicate ids, empty queries, malformed
      scope/origin, relevant∩acceptable overlap, unlabelled rules)
- [x] Chunk vs document gold separation; acceptable substitutes;
      scope preserved exactly (never broadened)
- [x] Metrics: hit/recall/MRR @{1,3,6,10} chunk+document separately,
      macro averages incl. zero-result labelled queries,
      failed excluded + counted, nearest-rank latency p50/p95
- [x] Runner over real `RetrievalService`: ordered final-evidence
      predictions deduped by rank, diagnostics (dense/lexical
      candidates + leg errors, degraded, truncated, parent-expanded
      count without recall inflation), bounded/scrubbed errors,
      candidate-pool recall reported unavailable
- [x] Smoke fixture: 4 docs, multiple chunks each, deterministic
      ids, 8 queries incl. lexical-distinctive, overlapping,
      scoped, document-only, unlabelled no-match diagnostic;
      labelled synthetic, temp storage, fake providers
- [x] CLI: run (fakes/sqlite/live + --allow-live guard + refuse
      missing DB), baseline comparison + thresholds, compare
      subcommand, exit codes (0 ok / 1 failures / 2 usage)
- [x] Reports: schema version, dataset hash, config, embedding,
      active index, git commit, mode, env verification; no paths/
      secrets; stable serialization
- [x] Comparison: dataset/config/index incompatibility detection,
      deltas, improved/regressed/newly-failed per query, thresholds
- [x] Committed artifacts: `backend/eval/smoke-dataset.json`,
      `backend/eval/baseline-smoke.json` (pinned by tests);
      default outputs under ignored `artifacts/`
- [x] Tests: dataset, metrics known-values, runner honesty,
      compare, smoke reproducibility + read-only, CLI guards,
      integration (closed-port honesty; live probe self-skips)
- [x] Docs: backend README Phase 5A section (schema + example,
      metrics, CLI, manual-labelling workflow, safety), root README
      status, specs
- [x] Full battery green (pytest/Ruff/format/Mypy); legacy untouched;
      no reranker/UI/GPU/production-ranking changes

Deferred (later phases, explicitly not evaluated here): a manually
labelled real-paper dataset (categories: single-paper lookup,
section-spanning, lexically distinctive, semantic, multi-paper
coverage, conflicting evidence, unanswerable, citation-support);
any reranker candidate measured against this harness; live-server
quality verification on a machine with Ollama + Qdrant running.

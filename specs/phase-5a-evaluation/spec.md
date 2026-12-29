# Phase 5A — Reproducible retrieval evaluation harness

## Purpose

Measure the existing Phase 4A hybrid retrieval pipeline
**deterministically and reproducibly** before any future reranker
or ranking change is contemplated. Evaluation precedes reranking:
without a labelled baseline, "improvement" claims are unfalsifiable
— a candidate change cannot be shown to help or regress per query,
and infrastructure failures can masquerade as poor retrieval. This
phase adds the harness only; production ranking is untouched.

## Non-goals (explicit)

- No reranker, no ranking/RRF/evidence-budget/chunking changes.
- No generation-model calls, chats, prompts, or UI in evaluation.
- No fabricated real-paper benchmark: the committed fixture is
  synthetic and labelled as such.
- No legacy migration; `app.py`/`engine.py` untouched.

## Dataset format (versioned JSON, format_version 1)

Top level: `format_version`, `name`, `revision`, `description`,
`corpus`, `methodology`, `synthetic`, `queries[]`.

Per query: `query_id`, `query`, `relevant_chunk_ids`,
`relevant_document_ids`, optional `acceptable_chunk_ids` (explicit
substitute chunks, reported separately), optional scope
`document_ids` (null = all ready documents; empty list is malformed,
never "all") and `origin`, plus `notes`/`category`/`tags`, and
`labelled` (default true).

Semantics:

- Chunk gold and document gold are **separate** metric families; a
  document match never counts as a chunk match and vice versa.
- `acceptable_chunk_ids` join the chunk-level relevant set for
  hit/recall/MRR; found-gold vs found-acceptable are reported per
  query. They must not overlap `relevant_chunk_ids`.
- Parent-expanded evidence counts by its child `chunk_id` only;
  expansion never creates extra hits for sibling chunks.
- `labelled: false` = explicitly unlabelled diagnostic: executed,
  reported separately, excluded from every aggregate denominator.
- Relevance is never inferred from LLM answers.
- Strict validation: unknown fields (both levels), duplicate query
  ids, duplicate ids within any list, relevant∩acceptable overlap,
  empty queries, empty scope list, invalid origin, unsupported
  format versions, and labelled queries without any gold are all
  rejected with `DatasetError`.

## Runner + CLI

`ragbot/evaluation/{dataset,metrics,runner,smoke}.py` and
`python -m ragbot.evaluate`:

- `run` (default): `--dataset`, `--output`, `--mode`, `--baseline`,
  `--comparison-output`, `--threshold METRIC=VALUE` (repeatable),
  `--emit-dataset` (fakes mode).
- `compare`: `--baseline`, `--current`, `--output`, thresholds.
- Modes: `fakes` (default; synthetic smoke fixture in temp storage
  with fake providers), `sqlite` (configured database, lexical leg
  only — dense providers replaced by unavailable fakes), `live`
  (configured Ollama + Qdrant). `sqlite`/`live` require the explicit
  `--allow-live` opt-in and refuse to create a missing database.

Execution uses the real `RetrievalService` with each query's scope
preserved exactly, once per query, one fixed retrieval config per
run. Predicted chunk/document ids are the ordered final evidence,
deduplicated preserving rank. Per query the report records found/
missing gold (chunk and document, gold vs acceptable), first
relevant ranks, evidence count, parent-expanded count, truncation,
degraded state, dense/lexical candidate counts and leg errors,
latency, and bounded/scrubbed errors. Provider/execution failures
are `failed` queries with codes — excluded from denominators, never
converted to zero-result scores. If **no** query executes, the CLI
still writes the report and exits 1.

Safety: evaluation never calls the generation model, creates
chats/generation requests, writes Qdrant, activates/rebuilds an
index, or modifies documents/chunks/FTS5/manifests/settings.

## Metrics (macro-averaged, deterministic)

Over eligible labelled, successfully evaluated queries (valid
zero-result queries included as zeros):

- counts: queries / evaluated / failed / zero-result / degraded /
  truncated, evidence-count distribution;
- chunk + document (separately): hit rate@k, recall@k, MRR@k for
  k ∈ {1, 3, 6, 10}; recall@k = |G ∩ P@k| / |G|; reciprocal rank is
  0 when no relevant item is within k;
- latency p50/p95 by nearest-rank; descriptive only, never a gate;
  fake-mode timings are labelled by `execution_mode`.

Candidate-pool recall is reported **unavailable**: the retrieval
service exposes candidate counts, not pre-evidence ordered ids.

## Reports and comparison

JSON report (schema_version 1): dataset name/revision/format/
corpus/synthetic/**content hash** (SHA-256 of file bytes, or
canonical JSON for the in-memory smoke dataset), retrieval config,
embedding provider/model/dimension, active-index identity when
available, app git commit when detectable, timestamp, execution
mode, environment verification status, summary aggregates,
per-query entries, errors list. No absolute local paths (error
details are bounded and scrubbed), no secrets/env dumps, no corpora.

Comparison verifies dataset identity (name+revision+hash),
retrieval config, and index identity (version/collection/model/
dimension). Any difference ⇒ **incomparable** verdict with named
reasons; deltas are still listed for inspection but must not be
read as improvement. Optional per-metric tolerated-drop thresholds
flag regressions beyond tolerance. Per-query improved/regressed
lists compare (chunk recall@10, chunk RR@10) lexicographically;
newly-failed/newly-evaluated transitions are listed separately.
Comparisons never auto-replace baselines.

Default artifacts belong in an ignored `artifacts/` directory.
Committed under `backend/eval/`: `smoke-dataset.json` (resolved
deterministic fixture dataset) and `baseline-smoke.json` (expected
fakes-mode baseline). Tests pin both against fresh builds.

## Smoke fixture

Four small distinct-topic documents (turbines, coffee, bees,
tides) imported/chunked/indexed through the real code paths into
temp SQLite with a token-hash fake embedder and in-memory cosine
index. Deterministic UUID substitution during the build makes ids
and the dataset hash byte-reproducible. Eight queries: lexical-
distinctive, overview with acceptable substitute, overlapping
candidates, scoped, two semantic, document-level-only, and one
unlabelled no-match diagnostic. It exercises harness mechanics
only; it is not evidence of real research-RAG quality.

## Verification

Unit tests pin dataset validation, metric known-values (perfect/
partial/beyond-k/zero-result/failed-excluded/chunk-vs-document
separation), runner failure honesty, scrubbing, comparison
incomparability/improved-regressed/thresholds, fixture
reproducibility/read-only behaviour, and CLI guards/exit codes.
Integration: closed-port live runs must fail honestly; reachable-
server probe reporting self-skips when servers are down (a skip is
never live verification). Live Ollama/Qdrant retrieval quality in
this sandbox remains **unverified**.

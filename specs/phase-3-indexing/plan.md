# Phase 3 plan — embeddings + durable Qdrant indexing

1. **Config**: Qdrant alias, embedding/Qdrant timeouts, bounded batch
   sizes (1..1024), indexing lease/poll/attempts. LLM tag untouched.
2. **Ollama provider**: bounded batching (order-preserving), non-finite
   rejection, HTTP status on errors, declared serialization/
   normalization identity. No pulls, ever.
3. **Qdrant provider** (`providers/qdrant.py`, stdlib transport):
   health probe, collection inspect/create (dimension+distance),
   payload indexes, batched upserts (`wait=true`), exact counts,
   alias list + atomic set. Metadata-only payloads.
4. **Repos**: `claim_next_indexing_job` (awaiting_indexing lease);
   owner heartbeat while parked-claimed; documents
   `complete_indexing` (stamp+ready atomically), `restamp_index_metadata`,
   counts, offset paging; manifests list/update_counts/set_metadata/
   reopen_building. No migration — metadata_json carries the rest.
5. **IndexingService**: fingerprint components (incl. probed dimension),
   initial activation (create→index→alias→activate), reconcile,
   per-document embed→upsert→verify→ready with deferral boundary at
   pre-flight, maintenance-mode rebuild (staging build, exact-count
   validation, alias switch, activation marker, restamp), ops status.
6. **IndexingWorker**: recover → maintenance gate → ensure → claim →
   index; defer on transient pre-flight failure; fail+continue otherwise.
7. **Parse worker**: reset mid-indexing documents on requeue (crash
   chain); shared `LeaseLostError`.
8. **CLI**: `ragbot.worker` runs both loops; `ragbot.index_admin`
   activate/rebuild/status/clear-maintenance.
9. **API**: readiness probes + `index` capability states; read-only
   `GET /api/v1/index/status`. Liveness untouched.
10. **Dev infra**: `backend/docker-compose.qdrant.yml` (pinned image,
    loopback-only REST, named volume), `.env.example`, READMEs.
11. **Tests**: fakes for embedder/Qdrant; provider suites; service
    failure/recovery matrix; rebuild boundaries; API states; config;
    CLI subprocess; opt-in real-server integration tests.

## Out of scope

Chat/generation, retrieval/search endpoints, hybrid/FTS5, reranking,
UI, GPU/offload control, zero-downtime rebuild.

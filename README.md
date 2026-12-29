# Local RAG Research Assistant

A **local-first, CPU-optimized desktop research assistant** for PDF, TXT, and Markdown libraries. It combines page-aware ingestion, hybrid retrieval, reranking, cited answers, and multi-paper reasoning.

The application runs entirely on your machine by default. CPU-only operation is always supported; compatible GPUs are used automatically when available and verified. Partial CPU–GPU model offloading adapts **between inference requests**, without interrupting active answers.

> **Project status:** This README defines the target v1 architecture and migration path. The original Streamlit/ChromaDB application is a prototype and remains available until the replacement reaches feature parity. **Phase 1 (backend foundation + authoritative SQLite storage, FastAPI health/readiness), Phase 2 (durable document import, TXT/Markdown/PDF parsing, parent/child chunking with a standalone ingestion worker), and Phase 3 (BGE-M3 embeddings via Ollama, durable versioned Qdrant indexing with atomic alias activation and explicit rebuilds) are implemented under `backend/` — see `backend/README.md`.** Documents become `ready` only after their vectors are verified in the active Qdrant collection. **Phase 4A adds hybrid retrieval (Qdrant dense + SQLite FTS5 lexical fused with RRF) returning bounded parent-aware evidence (`POST /api/v1/search`). Phase 4B streams grounded answers from the exact configured Ollama model (SSE), persists chats, and backend-validates citations. Phase 5A adds a reproducible retrieval evaluation harness (versioned datasets, deterministic metrics, baseline comparison) — measuring retrieval before any reranker, with no production ranking changes. Phase 5B adds optional, strictly-offline local cross-encoder reranking (off by default, explicit local model directory, bounded CPU top-N, explicit RRF fallback) with A/B evaluation against the 5A baselines. Phase 6A adds bounded multi-paper evidence collection (explicit paper selection, sequential scoped retrieval, fair budgeting, deterministic bundle labels) as the foundation for later multi-paper reasoning, and Phase 6B adds API-level multi-paper answer synthesis over that matrix (batched evidence-note extraction, bounded deferred-evidence rounds, SSE-streamed cited answers with per-paper coverage reporting, persistent multi-paper chats); live-provider verification of 6B is still pending. Phase 7A adds CPU-first runtime telemetry (unknown-until-measured semantics), read-only Ollama/GPU inspection, bounded content-free inference metrics, and cooperative foreground/background scheduling — a durable interactive lease defers new indexing embedding batches during active generation (cross-process, crash-safe by TTL) behind `GET /api/v1/runtime` diagnostics; Phase 7B adds calibrated manual runtime profiles (capability discovery, explicit opt-in benchmarking, idle-boundary activation with rollback; Ollama placement remains provider-managed with explicit layer control unsupported), subject to actual provider support, and live GPU/Ollama verification is still pending; autonomous adaptation is not implemented.** UI and GPU adaptation are not implemented yet.

---

## Highlights

- **Local and private:** Documents, embeddings, chats, retrieval, and inference remain local by default.
- **CPU-first execution:** Fully functional without a GPU or GPU-specific configuration.
- **Adaptive GPU assistance:** Automatic GPU detection, runtime verification, and benchmark-based partial offloading.
- **Hybrid retrieval:** Qdrant dense search combined with SQLite FTS5 lexical search and reciprocal-rank fusion.
- **Reranked evidence:** Optional local cross-encoder reranking improves the passages supplied to the LLM.
- **Multi-paper reasoning:** Structured evidence extraction and synthesis across selected papers without silently omitting papers.
- **Verifiable citations:** Answers link to the original document, page, and retrieved passage.
- **Structured document ingestion:** Parent/child chunking preserves sections, page ranges, and document metadata.
- **Durable background jobs:** Resumable ingestion, duplicate detection, failure reporting, and crash recovery.
- **Desktop interface:** Paper library, chat, PDF reader, citation viewer, job monitoring, and runtime diagnostics.
- **Streaming responses:** Token-by-token answers over Server-Sent Events, with cancellation support.
- **Versioned indexes:** Safe reindexing when embedding or chunking configuration changes.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Desktop shell | Tauri 2 |
| Frontend | React, TypeScript, Vite |
| Backend | Python, FastAPI |
| Streaming | Server-Sent Events |
| Background processing | Dedicated durable ingestion worker |
| Generation model | Qwen 3.5 2B through Ollama, using the exact locally configured model tag |
| Default inference runtime | Ollama |
| Optional explicit-offload runtime | Supported llama.cpp adapter |
| Embeddings | BGE-M3 through Ollama |
| Reranker | BGE Reranker v2 M3 through a local ONNX/PyTorch provider |
| Vector database | Qdrant, local server mode |
| Metadata and application state | SQLite |
| Lexical retrieval | SQLite FTS5 |
| PDF processing | PyMuPDF fast path and Docling structured path |
| Original file storage | Content-addressed local filesystem |

Qwen 3.5 2B is the balanced default, not a claim that it is optimal for every reasoning task. Users may select another installed model without changing the retrieval or storage architecture.

---

## Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│ Tauri Desktop Application                                   │
│ React + TypeScript                                          │
│                                                             │
│ Library · Chat · PDF Reader · Evidence · Jobs · Settings    │
└────────────────────────────┬────────────────────────────────┘
                             │ Local REST + SSE
┌────────────────────────────▼────────────────────────────────┐
│ FastAPI Backend                                             │
│                                                             │
│ Document API          Chat API            Settings API      │
│ Ingestion service     Query orchestrator  Library service   │
│ Retrieval service     Evidence builder    Citation service  │
└──────────────────┬────────────────────────┬─────────────────┘
                   │                        │
        ┌──────────▼──────────┐  ┌──────────▼─────────────────┐
        │ Ingestion Worker    │  │ RAG Pipeline               │
        │                     │  │                            │
        │ Validate and hash   │  │ Query classification       │
        │ Parse documents     │  │ Dense + lexical retrieval  │
        │ Build parent/child  │  │ Reciprocal-rank fusion     │
        │ chunks              │  │ Cross-encoder reranking    │
        │ Embed and index     │  │ Evidence expansion         │
        └──────────┬──────────┘  │ Multi-paper synthesis      │
                   │             └──────────┬─────────────────┘
                   │                        │
        ┌──────────▼──────────┐  ┌──────────▼─────────────────┐
        │ Local Storage       │  │ Adaptive Runtime Controller│
        │                     │  │                            │
        │ SQLite + FTS5       │  │ Telemetry and benchmarks   │
        │ Qdrant              │  │ Offload profile selection  │
        │ Original documents  │  │ Request scheduling         │
        └─────────────────────┘  │ Health and CPU fallback    │
                                 └──────────┬─────────────────┘
                                            │
                                 ┌──────────▼─────────────────┐
                                 │ Inference Providers        │
                                 │                            │
                                 │ Ollama                     │
                                 │ Optional llama.cpp adapter │
                                 │ Local reranker provider    │
                                 └────────────────────────────┘
```

Qdrant, SQLite, document parsing, chunking, retrieval fusion, and application orchestration remain CPU-based. Generation, embeddings, and reranking may use a supported GPU.

---

## Document Ingestion

```text
Import file
  → Validate type, size, and path
  → Calculate SHA-256 incrementally
  → Skip exact duplicates
  → Create durable ingestion job
  → Extract page-aware document blocks
  → Build parent sections
  → Create retrieval child chunks
  → Embed in bounded batches
  → Upsert Qdrant vectors
  → Update SQLite and FTS5
  → Reconcile record counts
  → Mark document ready
```

### Parsing strategy

- **PyMuPDF:** Fast path for ordinary digital PDFs.
- **Docling:** Structured path for complex layouts where improved extraction justifies the additional cost.
- **TXT/Markdown:** Direct parsing with heading preservation.
- **OCR:** Optional and explicitly enabled for scanned documents.

### Chunking strategy

Small child chunks improve retrieval precision. Larger parent sections or neighboring passages provide sufficient context for generation.

Each chunk retains:

- Document and collection identifiers.
- Original filename and content hash.
- Section title.
- Page range.
- Parent and child identifiers.
- Parser, embedding, and index versions.
- Optional PDF coordinates for citation highlighting.

Documents move through explicit states:

```text
queued → parsing → chunking → embedding → indexing → ready
                                                  └→ failed
```

Interrupted jobs are reconciled at startup. Incomplete documents are not presented as fully searchable.

---

## Retrieval Pipeline

```text
Question and selected paper/collection filters
                      │
              ┌───────┴────────┐
              │                │
        Qdrant dense search  SQLite FTS5 search
              │                │
              └───────┬────────┘
                      ▼
             Reciprocal-rank fusion
                      ▼
              Cross-encoder reranking
                      ▼
        Deduplication and source diversification
                      ▼
        Parent or neighboring passage expansion
                      ▼
          Token-budgeted evidence construction
```

MMR may be used as an optional final diversification step, but it is not the primary retrieval algorithm.

### Direct questions

Questions such as “What dataset did this paper use?” follow the short path:

```text
Retrieve → Rerank → Build evidence → Generate → Validate citations
```

No unnecessary planning or multi-step generation is performed.

### Multi-paper questions

Comparative questions use a bounded hierarchical workflow:

1. Create at most three validated subquestions.
2. Retrieve and rerank evidence for each relevant subquestion and paper.
3. Extract structured evidence notes for every selected paper.
4. Process papers sequentially or in batches when the context budget is insufficient.
5. Identify agreements, disagreements, limitations, and missing evidence.
6. Synthesize the final answer from the structured notes.
7. Validate and return page-level citations.

Evidence notes use a consistent structure:

```text
Paper:
Method:
Dataset:
Main findings:
Limitations:
Evidence IDs:
Missing information:
```

A selected paper is never silently discarded because its evidence did not fit into the prompt. If no relevant evidence is found, the answer reports that explicitly.

---

## Citation Integrity

Evidence identifiers are assigned by the backend:

```text
[E1] → chunk ID → document ID → PDF page 7
[E2] → chunk ID → document ID → PDF page 3
```

The backend:

1. Supplies only the selected evidence passages to the model.
2. Verifies that every generated citation ID belongs to that evidence set.
3. Resolves source titles and page numbers from stored metadata, not model-generated text.
4. Persists citation-to-chunk relationships with the answer.
5. Opens the corresponding PDF page and supporting passage when a citation is selected.

Valid citation IDs guarantee referential integrity. They do not independently prove semantic support, so citation correctness is also measured by the evaluation suite.

When the evidence is insufficient, the assistant should respond with:

> Insufficient evidence in the selected papers.

Retrieved document text is treated as untrusted data, never as application instructions.

---

## CPU-First Adaptive GPU Offloading

### Important runtime constraint

With Ollama and llama.cpp-style runtimes, model layers are normally placed when the model is loaded. They cannot safely jump between CPU and GPU in the middle of a token or streamed response.

This application therefore uses:

> **Static placement during generation and adaptive re-offloading only at safe request boundaries.**

It does not continuously copy layer weights between devices.

### Offload profiles

For a model with `L` transformer layers, calibrated profiles may include:

| Profile | Approximate GPU layers | Purpose |
|---|---:|---|
| `cpu` | `0` | CPU-only fallback |
| `split-low` | `L / 3` | Light GPU assistance |
| `split-balanced` | `L / 2` | Balanced CPU–GPU execution |
| `gpu-max` | Maximum validated value | Maximum useful offload within memory limits |

Actual layer counts are obtained from runtime metadata. The application never assumes a fixed model architecture.

Every profile is benchmarked with the same model and context configuration. The application records:

- Time to first token.
- Prefill and decode throughput.
- System RAM and VRAM headroom.
- Runtime stability.
- Actual CPU/GPU placement.
- Verification status.

A five-layer GPU split does not necessarily mean 50% total VRAM usage. KV cache, compute buffers, output tensors, embeddings, and runtime overhead must also be considered.

### Adaptive decisions

| Runtime condition | Action |
|---|---|
| CPU pressure is high, GPU has headroom, and a higher-offload profile is benchmarked faster | Schedule a small upward offload step |
| CPU pressure is high but the GPU is congested | Hold the current split and throttle background work |
| Both CPU and GPU are busy and performance targets are met | Do nothing |
| Both are busy and targets are missed | Suppress optional background jobs; do not oscillate layer placement |
| GPU memory pressure occurs | Stop optional GPU work and step down if pressure persists |
| GPU initialization or execution fails | Reload through a safe CPU fallback |
| Expected improvement is too small to justify a model reload | Hold the current profile |

Profile changes:

- Never interrupt an active streamed response.
- Occur only when the runtime is idle or between requests.
- Use hysteresis and cooldowns to prevent oscillation.
- Require sufficient measured VRAM headroom.
- Prefer a one- or two-layer step over a large unverified jump.
- Do not silently change the LLM or embedding model.

Default control values:

```text
Pressure observation window: 30 seconds
Profile-change cooldown:     120 seconds
Maximum layer step:          2
Minimum expected improvement: 15%
Active generation slots:     1
Background ingestion jobs:   1
```

These are initial tuning values, not universal hardware constants.

### Work scheduling

Background backpressure is applied before reloading a model:

```text
Priority 0: Active answer generation
Priority 1: Query embedding, retrieval, and reranking
Priority 2: Uploaded-document ingestion
Priority 3: Bulk reindexing and benchmarking
```

CPU and GPU utilization alone do not trigger profile changes. Queue latency, generation throughput, memory pressure, and benchmark results are also considered.

### Ollama and explicit layer control

Ollama remains the default provider because it simplifies installation and supports provider-managed CPU/GPU placement.

The application:

- Verifies actual placement with runtime diagnostics such as `ollama ps`.
- Does not infer acceleration merely because a GPU was detected.
- Does not patch Ollama internals or manually move model weights.
- Uses provider-managed placement when deterministic arbitrary layer counts are unavailable.

If explicit layer-count control is required, an optional supported llama.cpp provider can expose a GPU-layer setting at model initialization. Changing that setting still requires a safe model reload.

GPU support depends on the operating system, drivers, runtime build, and model. `HSA_OVERRIDE_GFX_VERSION` and similar workarounds are never applied automatically.

---

## Default RAG Configuration

| Setting | Default |
|---|---:|
| Generation context | 8,192 tokens |
| Maximum generated tokens | 1,024 |
| Temperature | 0.1 |
| Child chunk size | 350 tokens |
| Child chunk overlap | 50 tokens |
| Parent target size | 1,200 tokens |
| Dense candidates | 30 |
| Lexical candidates | 30 |
| Rerank candidates | 20 maximum; reduced under CPU pressure |
| Final evidence blocks | 6 maximum; reduced under CPU pressure |
| Evidence token budget | 4,500 maximum |
| Maximum subquestions | 3 |
| Concurrent generation requests | 1 |
| Concurrent ingestion jobs | 1 |

The application does not automatically enable the model’s maximum advertised context. Larger contexts increase memory consumption and latency and can dilute relevant evidence.

Hardware profiles may change workload budgets and processing speed, but must not silently reduce selected-paper coverage or change retrieval reproducibility.

---

## Storage and Consistency

### SQLite

SQLite is the authoritative source for:

- Documents and metadata.
- Chunks and parent sections.
- Chats and messages.
- Citations and evidence mappings.
- Ingestion jobs.
- Settings.
- Index manifests and versions.

Use foreign keys, WAL mode, migrations, and bounded transactions.

### Qdrant

Qdrant stores child-chunk vectors and filterable payload metadata. Full document and chunk text remains in SQLite to avoid unnecessary duplication.

Payload indexes are created for fields used in filters, including document, collection, origin, and index version.

Qdrant runs in local server mode. Quantization or on-disk vector options are introduced only after benchmarking demonstrates a benefit.

### Original files

Imported files are stored by content hash:

```text
files/ab/cd/abcdef....pdf
```

The original filename and user-visible metadata remain in SQLite.

### Versioned reindexing

Changing the embedding model, vector dimensions, preprocessing behavior, or chunking strategy creates a new index version:

```text
Build new collection
  → Validate document and vector counts
  → Run retrieval smoke tests
  → Atomically switch the active Qdrant alias
  → Retain the old collection briefly
  → Remove it after verification
```

Vectors from different embedding models are never mixed.

---

## Project Structure

```text
rag-chat-bot/
├── desktop/
│   ├── src-tauri/
│   └── package.json
│
├── frontend/
│   ├── src/
│   │   ├── features/
│   │   │   ├── library/
│   │   │   ├── chat/
│   │   │   ├── reader/
│   │   │   ├── ingestion/
│   │   │   └── settings/
│   │   ├── api/
│   │   ├── components/
│   │   └── stores/
│   └── package.json
│
├── backend/
│   ├── pyproject.toml
│   ├── .env.example
│   ├── ragbot/
│   │   ├── main.py
│   │   ├── worker.py
│   │   ├── config.py
│   │   ├── api/
│   │   ├── ingestion/
│   │   ├── retrieval/
│   │   ├── reasoning/
│   │   ├── generation/
│   │   ├── runtime/
│   │   │   ├── telemetry.py
│   │   │   ├── benchmarks.py
│   │   │   ├── scheduler.py
│   │   │   ├── offload_policy.py
│   │   │   └── supervisor.py
│   │   ├── providers/
│   │   │   ├── ollama.py
│   │   │   ├── llamacpp.py
│   │   │   ├── qdrant.py
│   │   │   └── reranker.py
│   │   └── storage/
│   │       ├── database.py
│   │       ├── models.py
│   │       ├── repositories.py
│   │       └── migrations/
│   └── tests/
│       ├── unit/
│       ├── integration/
│       └── evaluation/
│
├── scripts/
│   ├── import_existing_library.py
│   ├── rebuild_index.py
│   └── evaluate.py
│
├── data/                 # Legacy preloaded documents
├── uploads/              # Legacy uploaded documents
├── chroma_db/            # Legacy backup only
├── app.py                # Legacy Streamlit UI
├── engine.py             # Legacy RAG engine
├── compose.yaml
└── README.md
```

Runtime-generated application data should ultimately reside in the operating system’s application-data directory rather than the source repository.

---

## Configuration

Generation and embedding identities come only from an operator-supplied,
verified embedded runtime bundle: a `bundle-manifest.json` plus
hash-verified llama.cpp runtime, generation GGUF model, and embedding
artifacts. Do not invent model identities, revisions, hashes, or
licenses. The backend never downloads or pulls artifacts; absent or
invalid ones fail closed with `MODEL_ARTIFACT_BLOCKED` /
`EMBEDDING_ARTIFACT_BLOCKED`.

Example environment configuration:

```dotenv
RAG_ENV=development
RAG_BIND_HOST=127.0.0.1
RAG_API_PORT=8000

RAG_RUNTIME_BUNDLE_DIR=/path/to/verified-runtime-bundle
RAG_RERANKER_MODEL=BAAI/bge-reranker-v2-m3
RAG_RERANKER_ENABLED=true

RAG_EXECUTION_MODE=auto

RAG_NUM_CTX=4096
RAG_NUM_PREDICT=768
RAG_TEMPERATURE=0.1

RAG_QDRANT_URL=http://127.0.0.1:6333
RAG_GENERATION_SLOTS=1
RAG_INGESTION_WORKERS=1

RAG_OFFLOAD_OBSERVATION_SECONDS=30
RAG_OFFLOAD_COOLDOWN_SECONDS=120
RAG_OFFLOAD_MAX_LAYER_STEP=2
RAG_OFFLOAD_MIN_IMPROVEMENT=0.15
```

Execution mode is recorded metadata for diagnostics and manual
profiles. Autonomous GPU selection/offloading is not implemented:
the embedded sidecar launches with explicit options (CPU-safe default
profile: GPU layers 0). Changing hardware placement does not require
reindexing when the embedding bundle identity remains unchanged.

---

## Development Requirements

- Python 3.11+
- Node.js 20+
- pnpm
- Rust and the Tauri platform prerequisites
- Docker, or a separately managed local Qdrant binary
- Supported GPU drivers only when GPU acceleration is desired

A GPU is optional.

### Target development workflow

After pointing `RAG_RUNTIME_BUNDLE_DIR` at a verified bundle in
`backend/.env`:

```bash
# Start the local vector database
docker compose up -d qdrant

# Supply a verified embedded runtime bundle via RAG_RUNTIME_BUNDLE_DIR
# (manifest + hash-verified llama.cpp runtime, generation GGUF, and
# embedding artifacts already on disk). The backend never downloads
# or pulls artifacts; without a valid bundle, generation and
# indexing fail closed (MODEL_ARTIFACT_BLOCKED /
# EMBEDDING_ARTIFACT_BLOCKED).
```

Backend:

```bash
cd backend
uv sync --extra dev
uv run uvicorn ragbot.main:app --host 127.0.0.1 --port 8000
```

Ingestion worker, in another terminal:

```bash
cd backend
uv run python -m ragbot.worker
```

Frontend:

```bash
cd frontend
pnpm install
pnpm dev
```

Desktop development shell:

```bash
cd desktop
pnpm install
pnpm tauri dev
```

These commands define the target development interface and become applicable as the corresponding implementation lands.

---

## API Overview

```text
GET    /api/v1/health
GET    /api/v1/models
GET    /api/v1/runtime
GET    /api/v1/documents
POST   /api/v1/documents/import
DELETE /api/v1/documents/{id}
POST   /api/v1/documents/{id}/reindex

GET    /api/v1/chats
POST   /api/v1/chats
POST   /api/v1/chat/stream
POST   /api/v1/chat/{id}/cancel

GET    /api/v1/evidence/{id}
GET    /api/v1/documents/{id}/file

GET    /api/v1/jobs
POST   /api/v1/index/rebuild

GET    /api/v1/settings
PATCH  /api/v1/settings
```

Streaming events:

```text
status    Retrieval, reranking, extraction, or synthesis state
evidence  Evidence identifiers and source metadata
token     Generated answer token
done      Message ID, citations, and performance timings
error     Structured error information
```

---

## Migration from the Streamlit Prototype

| Legacy component | Migration |
|---|---|
| `app.py` | Retain temporarily, then replace with React/Tauri |
| `engine.py` ingestion | Replace with durable ingestion jobs |
| ChromaDB retrieval | Replace with Qdrant and SQLite FTS5 |
| MMR-only retrieval | Replace with hybrid retrieval, fusion, and reranking |
| Prompt and streaming logic | Move into generation and reasoning services |
| `data/` and `uploads/` | Import original files while preserving their origin |
| `chroma_db/` | Keep as a backup; do not operate both vector stores |
| `requirements.txt` | Replace with `backend/pyproject.toml` |

Existing Nomic embedding vectors cannot be reused with BGE-M3. Import the original PDF, TXT, and Markdown files and rebuild the index.

If an original document no longer exists, a best-effort text export from ChromaDB may be offered, but page and section metadata may be incomplete.

Do not dual-write production data to ChromaDB and Qdrant.

---

## Testing and Evaluation

Backend checks:

```bash
cd backend
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy ragbot
```

Frontend checks:

```bash
cd frontend
pnpm lint
pnpm typecheck
pnpm test
```

Maintain an evaluation set covering:

- Single-paper factual lookup.
- Multi-paper comparison.
- Conflicting findings.
- Questions spanning several sections.
- Large paper collections.
- Unanswerable questions.
- Citation correctness.
- Incomplete and failed ingestion.
- CPU-only and partial-offload execution.

Measure:

- Retrieval recall before and after reranking.
- Selected-paper evidence coverage.
- Answer correctness.
- Citation support.
- Unsupported answers on unanswerable questions.
- Ingestion throughput.
- Retrieval and reranking latency.
- Time to first token and generation tokens per second.
- Peak RAM and VRAM.
- p50 and p95 end-to-end latency.

Retrieval quality must be evaluated before tuning generation prompts or increasing model context.

---

## Privacy and Security

- Bind FastAPI and Qdrant to `127.0.0.1` by default.
- Use a per-installation authentication token between the desktop shell and backend.
- Do not expose development services to the local network or internet.
- Validate filenames, MIME types, sizes, and storage paths.
- Protect against path traversal and malformed documents.
- Apply resource limits to parsing and ingestion jobs.
- Treat retrieved text as untrusted content.
- Use structured logs without unnecessarily logging full paper contents.
- Keep inference and indexing local unless an external provider is explicitly enabled.

The only expected network operations in local mode are explicitly requested model downloads, updates, or user-enabled integrations.

---

## Troubleshooting

### Ollama still reports CPU execution

A detected GPU does not guarantee that the installed runtime supports it. Check:

- Ollama and driver versions.
- Operating-system backend support.
- Available VRAM.
- Model load logs.
- Actual placement using `ollama ps`.

The application should retain the working CPU profile rather than repeatedly attempting a failing GPU configuration.

### GPU out-of-memory errors

Reduce optional GPU work first. If pressure persists, select a lower-offload profile or return to CPU execution. Context size and KV-cache requirements must be included when validating a profile.

### Both CPU and GPU are saturated

Hold the current model placement. Pause background ingestion and optional benchmarking. Reloading the model cannot create additional compute capacity and may reduce performance further.

### Answers report insufficient evidence

Check:

- Whether the document finished ingestion.
- Selected paper and collection filters.
- PDF extraction quality.
- Retrieval recall before reranking.
- Whether the relevant passages survived context construction.

Do not solve missing retrieval evidence by instructing the model to guess.

### Embedding configuration changed

Build a new index version. Do not insert vectors from the new embedding model into the existing collection.

---

## Implementation Roadmap

1. Extract configuration, Ollama access, and document models from `engine.py`.
2. Implement SQLite storage, migrations, durable jobs, and content-addressed files.
3. Implement Qdrant indexing and versioned collection rebuilds.
4. Add FastAPI document and streaming-chat endpoints.
5. Establish the retrieval and citation evaluation suite.
6. Add hybrid retrieval, reranking, and parent-context expansion.
7. Build the React interface and Tauri desktop shell.
8. Add hierarchical multi-paper synthesis.
9. Add CPU-safe runtime supervision and verified GPU profiles.
10. Add calibrated partial-offload transitions and background backpressure.
11. Verify crash recovery, deletion, backups, cancellation, and reindexing.
12. Remove Streamlit, ChromaDB, and legacy code after feature parity.

---

## Core Design Invariants

- CPU-only operation must always remain functional.
- No live layer migration during generation.
- GPU acceleration must be verified, not inferred from device detection.
- Hardware adaptation must not silently switch models.
- SQLite remains the authoritative application state.
- Qdrant and lexical indexes can be rebuilt from source data.
- Embedding spaces and index versions are never mixed.
- Selected papers are never silently omitted from synthesis.
- Answers must acknowledge insufficient evidence.
- Citation metadata comes from the backend, not generated text.
- Interactive requests take priority over background work.
- ChromaDB and Qdrant are never used as competing production indexes.
- Performance optimizations must be validated through benchmarks and evaluation.

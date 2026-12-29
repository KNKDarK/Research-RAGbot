# Phase 4A — Hybrid retrieval (Qdrant dense + SQLite FTS5 lexical, RRF) and parent-aware evidence

## Purpose

Given indexed (`ready`) documents, `POST /api/v1/search` returns a
bounded, ordered set of evidence blocks — each labelled `E1…En` and
mapped to a durable `chunk_id`/`document_id` — from **hybrid**
retrieval, without any LLM generation. Phase 4B will consume this
evidence for cited answers; Phase 4A deliberately stops at evidence.

## Architecture

```
POST /api/v1/search {query, document_ids?, origin?, limit?}
  → validate request (non-empty query; scope semantics; bounded limit)
  → resolve ACTIVE index manifest; fingerprint must match config
       none                → 503 index_unavailable
       fingerprint conflict → 409 rebuild_required
  → dense leg    embed query verbatim (same serialization as indexing)
                 validate vector (finite; dimension == manifest)
                 alias must point at the active collection, else refuse
                 server-side filtered search (document_id / origin)
  → lexical leg  FTS5 MATCH over chunks_fts (safely quoted user text)
                 SQL-enforced ready + index_version + same scope filters
  → reciprocal-rank fusion by chunk_id (k = RAG_RRF_RANK_CONSTANT, 60)
                 tie-break: fused score, then chunk_id
  → SQLite revalidation of every candidate
                 (document ready; chunk stamped with active version;
                  scope re-applied) — Qdrant payloads never trusted
  → parent-aware evidence build (budget-bounded, E-labelled)
  → 200 {evidence, mappings, diagnostics, timing} | structured errors
```

Either leg failing degrades the response **explicitly**
(`degraded: true` + bounded `dense_error`/`lexical_error`); an empty
leg is not a failure. Retrieval is read-only: it never activates,
reconciles, indexes, or modifies manifests/vectors, and never needs
`RAG_LLM_MODEL`.

## Lexical index (migration v3)

- External-content FTS5 table `chunks_fts` over authoritative
  `chunks.text` (`content='chunks'`, `content_rowid='rowid'`,
  `unicode61 remove_diacritics 1`). The FTS index holds only inverted
  structures — chunk text is **not** duplicated (no embedding model
  needed for lexical), and **`VALUES('rebuild')` backfills existing
  chunks** during migration.
- AFTER INSERT / AFTER DELETE / AFTER UPDATE OF text triggers keep
  the index transactionally in sync. Reparse/retry replaces chunk
  rows inside one transaction, so no stale or duplicate entries can
  survive. The migration does not touch Qdrant.
- `fts5_available(conn)` probes capability explicitly (temp virtual
  table). Unavailable FTS5 degrades the lexical leg with a named
  error — there is **no silent Python full-scan fallback**.
- User query text is tokenized with the Phase 2 word-token rules and
  every token emitted as a quoted phrase joined by `OR`, with inner
  quotes doubled. Quotes, colons, parentheses, `AND`/`OR`/`NEAR`,
  and `*` in user input are literal text, never MATCH syntax, and
  cannot inject or error.

## Dense retrieval

- Server-side `POST /collections/{alias}/points/search` against the
  validated alias only (never a user-supplied collection name). The
  alias target must equal the active manifest's collection or the
  search refuses with `index_unavailable` rather than querying a
  stale collection.
- Query embedding uses the same provider/serialization/normalization
  as indexing (`verbatim-text-v1`, provider-returned vectors). The
  vector is validated finite and dimension-equal to the manifest;
  mismatch → `rebuild_required`.
- Server-side `must` filters on `document_id` (`any`) and `origin`
  (`value`) where provided. Hits return point id + score + metadata
  payload (`chunk_id` mapping); full text is always re-fetched from
  SQLite. Raw dense scores are never compared/added with BM25 scores.

## Fusion (RRF)

`score(chunk) = Σ_leg 1 / (k + rank_leg)`, k default 60
(`RAG_RRF_RANK_CONSTANT`, must be > 0). Defaults: dense candidates 30,
lexical candidates 30, final evidence 6 (`RAG_*_CANDIDATES` /
`RAG_FINAL_EVIDENCE_BLOCKS` from Phase 1), server cap
`RAG_RETRIEVAL_MAX_RESULTS` (25, ≤ 100). Ordering: fused score desc,
then `chunk_id` asc — fully deterministic. Per-leg diagnostics
(rank/score) are preserved on each evidence item. Bounded queries
only: no whole-table/vector loading into memory (single bounded IN
lookup for revalidation).

## Source scoping

- `document_ids` omitted → all ready documents. **Empty list is a
  validation error, never "all".** Duplicates collapse; unknown ids
  match nothing (scope is never broadened).
- `origin` must be a `DocumentOrigin` value (`preloaded`/`uploaded`).
- Filters apply to **both** legs (Qdrant payload filters + lexical
  SQL) *and* are re-applied during SQLite revalidation, so merging
  legs can never bypass scope or visibility (queued/failed/deleted/
  awaiting documents never yield evidence).

## Parent-aware evidence

Per item: response-scoped label `E1…`, `chunk_id`, `document_id`,
`parent_id`, display filename/title, `origin`, `section_title`,
one-based `page_start`/`page_end`, exact text, `text_kind`
(`child`|`parent`), `truncated`, `parent_label`, and dense/lexical/
RRF diagnostics. Rules:

- Labels are deterministic and unique per response; `chunk_id` is
  the durable identity (Phase 4B citations/evidence detail build on
  this mapping). Documents are never combined into one item.
- Parent text is expanded at most once per response; later children
  of an included parent fall back to child text with `parent_label`
  pointing at the label that carried the parent.
- Budget (`RAG_EVIDENCE_TOKEN_BUDGET`, default 4500) is a
  **word-token approximation** (Phase 2 tokenizer strategy) — an
  honest sizing estimate, never claimed as exact Qwen/BGE tokenizer
  counts. The budget is never silently exceeded: complete evidence
  is preferred; if even the first child cannot fit it is truncated
  deterministically on a token boundary and recorded
  (`truncated: true`); later over-budget candidates are skipped and
  counted. An oversized parent falls back to its child chunk —
  one large parent never drops all evidence.
- Missing page/section metadata stays `null` — never fabricated.

## API contract

`POST /api/v1/search` → 200 with query scope used, ordered evidence,
E→chunk/document mappings (the evidence items themselves), applied
filters, `count`, `truncated`, `estimated_tokens`, `timing_ms`
(dense/lexical/total), and bounded diagnostics (`degraded`,
`dense_error`, `lexical_error`, candidate counts). Errors use the
standard envelope with specific codes: `validation_error` (422),
`rebuild_required` (409, with rebuild hint), `index_unavailable`
(503), `service_not_ready` (503, pre-lifespan),
`retrieval_unavailable` (503). No matches → successful empty result;
no answer field exists to fabricate. Liveness stays probe-free;
readiness gains a `retrieval` dependency (FTS5 capability) without
changing overall SQLite-based readiness.

## Explicitly out of scope (Phase 4B+)

LLM answer generation, chat/streaming, reranking/MMR/cross-encoders,
query rewriting, multi-paper planning, UI, GPU offloading, model
pulls/downloads. Retrieval never mutates the vector index.

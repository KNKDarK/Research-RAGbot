"""Parent-aware evidence construction (Phase 4A).

Converts fused retrieval candidates into an ordered, bounded evidence
bundle suitable for a future prompt builder — without invoking any
LLM. Guarantees:

* labels (``E1``, ``E2``, ...) are deterministic and unique within a
  response; ``chunk_id`` remains the durable identity a label maps to;
* parent text is expanded at most once per response (later children
  of an already-included parent fall back to their own child text,
  referencing the label that carried the parent);
* text from different documents is never combined into one item;
* the word-token budget (the Phase 2 approximation — **not** exact
  Qwen/BGE tokenizer counts) is never silently exceeded: complete
  evidence is preferred; when even a first child chunk cannot fit,
  it is truncated deterministically on a token boundary and the
  truncation is recorded; later over-budget candidates are skipped
  and likewise recorded;
* an oversized parent falls back to its child chunk instead of
  dropping the evidence entirely.

Missing page/section metadata is preserved as ``None`` — never
fabricated.
"""

from __future__ import annotations

from dataclasses import dataclass

from ragbot.documents import DocumentOrigin
from ragbot.ingestion.chunking import WordTokenTokenizer
from ragbot.storage.records import ChunkRecord, DocumentRecord, ParentSectionRecord

__all__ = [
    "PREVIEW_TOKENIZER_STRATEGY",
    "CandidateInput",
    "EvidenceBundle",
    "EvidenceItem",
    "build_evidence",
]

#: Token-counting strategy used for the evidence budget. This is the
#: Phase 2 word-token approximation (maximal ``\\w+`` runs or single
#: non-word/non-space characters). It is an honest sizing estimate,
#: NOT an exact Qwen/BGE tokenizer count.
PREVIEW_TOKENIZER_STRATEGY = "word-token-v1"


@dataclass(frozen=True)
class CandidateInput:
    """One fused candidate, revalidated against SQLite, ready to build."""

    chunk: ChunkRecord
    document: DocumentRecord
    parent: ParentSectionRecord | None
    title: str | None
    dense_rank: int | None
    dense_score: float | None
    lexical_rank: int | None
    lexical_score: float | None
    rrf_score: float
    # Phase 5B: cross-encoder score when reranking reordered this
    # candidate; None when reranking did not apply (RRF order kept).
    rerank_score: float | None = None


@dataclass(frozen=True)
class EvidenceItem:
    """One generation-ready evidence block with stable mapping."""

    label: str
    chunk_id: str
    document_id: str
    parent_id: str | None
    filename: str
    title: str | None
    origin: DocumentOrigin
    section_title: str | None
    page_start: int | None
    page_end: int | None
    text: str
    text_kind: str  # "child" | "parent"
    truncated: bool
    parent_label: str | None  # label that carried this parent, when deduped
    dense_rank: int | None
    dense_score: float | None
    lexical_rank: int | None
    lexical_score: float | None
    rrf_score: float
    estimated_tokens: int
    rerank_score: float | None = None


@dataclass(frozen=True)
class EvidenceBundle:
    items: tuple[EvidenceItem, ...]
    truncated: bool
    estimated_tokens: int
    skipped_for_budget: int


def _truncate_to_tokens(
    text: str, max_tokens: int, tokenizer: WordTokenTokenizer
) -> str:
    """Slice text at the end offset of token ``max_tokens`` (1-based)."""
    if max_tokens <= 0:
        return ""
    spans = tokenizer.tokenize_spans(text)
    if len(spans) <= max_tokens:
        return text
    return text[: spans[max_tokens - 1][2]]


def build_evidence(
    candidates: list[CandidateInput],
    *,
    limit: int,
    token_budget: int,
    tokenizer: WordTokenTokenizer | None = None,
) -> EvidenceBundle:
    """Build the bounded evidence bundle in fused-candidate order."""
    tokens = tokenizer or WordTokenTokenizer()
    if limit <= 0:
        raise ValueError("limit must be > 0")
    if token_budget <= 0:
        raise ValueError("token_budget must be > 0")

    items: list[EvidenceItem] = []
    used_parents: dict[str, str] = {}
    total_tokens = 0
    skipped_for_budget = 0
    truncated_any = False

    for candidate in candidates:
        if len(items) >= limit:
            break
        remaining = token_budget - total_tokens
        if remaining <= 0:
            truncated_any = True
            skipped_for_budget += 1
            continue

        chunk = candidate.chunk
        parent = candidate.parent
        parent_label: str | None = None
        chosen_text: str | None = None
        chosen_kind = "child"
        item_truncated = False

        if parent is not None and parent.id in used_parents:
            parent_label = used_parents[parent.id]
        elif parent is not None and tokens.count_tokens(parent.text) <= remaining:
            chosen_text = parent.text
            chosen_kind = "parent"

        if chosen_text is None:
            child_tokens = tokens.count_tokens(chunk.text)
            if child_tokens <= remaining:
                chosen_text = chunk.text
            elif not items:
                # Nothing fits yet: truncate the first child on a token
                # boundary rather than dropping all evidence.
                chosen_text = _truncate_to_tokens(chunk.text, remaining, tokens)
                item_truncated = True
            else:
                skipped_for_budget += 1
                truncated_any = True
                continue

        label = f"E{len(items) + 1}"
        if chosen_kind == "parent" and parent is not None:
            used_parents[parent.id] = label
        estimated = tokens.count_tokens(chosen_text)
        total_tokens += estimated
        truncated_any = truncated_any or item_truncated
        items.append(
            EvidenceItem(
                label=label,
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                parent_id=chunk.parent_id,
                filename=candidate.document.original_filename,
                title=candidate.title,
                origin=chunk.origin,
                section_title=chunk.section_title,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                text=chosen_text,
                text_kind=chosen_kind,
                truncated=item_truncated,
                parent_label=parent_label,
                dense_rank=candidate.dense_rank,
                dense_score=candidate.dense_score,
                lexical_rank=candidate.lexical_rank,
                lexical_score=candidate.lexical_score,
                rrf_score=candidate.rrf_score,
                estimated_tokens=estimated,
                rerank_score=candidate.rerank_score,
            )
        )

    return EvidenceBundle(
        items=tuple(items),
        truncated=truncated_any,
        estimated_tokens=total_tokens,
        skipped_for_budget=skipped_for_budget,
    )

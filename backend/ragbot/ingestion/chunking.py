"""Parent/child chunking with a documented tokenizer strategy.

Tokenizer strategy (explicit, Phase 2): a deterministic *word-token*
approximation — a token is a maximal run of word characters
(``\\w+``) or a single non-word, non-whitespace character. Whitespace
is never a token. Counts produced here are therefore **word-token
counts, not character counts and not any model's native tokenizer
counts**; they exist to budget chunk sizes consistently (README
defaults: ~350 child / ~1,200 parent). A later phase may swap in a
model tokenizer behind the same :class:`WordTokenTokenizer` interface
without changing chunk persistence.

Algorithm (deterministic, terminating):

* Each parsed block becomes one parent section, or several
  ``parent_target``-sized parents when the block alone is oversized
  (parents never overlap). Parents therefore never span blocks, so
  page ranges and section titles are exact per block.
* Each parent is cut into child windows of ``child_chunk_size`` tokens
  advancing by ``child_chunk_size - child_chunk_overlap`` (validated
  positive stride), so overlap can never loop: every step consumes at
  least one new token, and the final partial window ends the loop.
* Whitespace-only/zero-token text yields no parents/chunks and is
  rejected if it is all a document contains. Child text is sliced from
  the parent text by token character offsets, preserving the source
  wording exactly (no join artifacts).

IDs are deterministic (uuid5 over document id + ordinal), so a worker
retry regenerates identical parent/chunk IDs — paired with the
repository's replace-in-one-transaction, retries are idempotent.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence

from ragbot.config import Settings
from ragbot.documents import Chunk, DocumentOrigin, ParentSection
from ragbot.ingestion.parser import ParsedBlock

__all__ = [
    "CHUNKER_VERSION",
    "ChunkingError",
    "TokenSpan",
    "WordTokenTokenizer",
    "chunk_blocks",
]

CHUNKER_VERSION = "word-token-parent-child-v1"

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
_CHUNK_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "ragbot.chunking.v1")


class ChunkingError(ValueError):
    """The parsed blocks cannot produce any usable chunk."""


class WordTokenTokenizer:
    """Word-token approximation described in the module docstring."""

    def tokenize_spans(self, text: str) -> list[tuple[str, int, int]]:
        """Return ``(token, start_char, end_char)`` spans in order."""
        return [
            (match.group(0), match.start(), match.end())
            for match in _TOKEN_RE.finditer(text)
        ]

    def count_tokens(self, text: str) -> int:
        return len(self.tokenize_spans(text))


# Convenient alias matching the documented strategy name.
TokenSpan = tuple[str, int, int]


def _deterministic_id(document_id: str, kind: str, ordinal: int) -> str:
    return str(uuid.uuid5(_CHUNK_NAMESPACE, f"ragbot:{document_id}:{kind}:{ordinal}"))


def _parent_slices(spans: list[TokenSpan], parent_target: int) -> list[tuple[int, int]]:
    """Token-index ``[start, end)`` slices of at most ``parent_target``."""
    slices: list[tuple[int, int]] = []
    start = 0
    while start < len(spans):
        end = min(start + parent_target, len(spans))
        slices.append((start, end))
        start = end
    return slices


def _child_windows(
    token_count: int, child_size: int, overlap: int
) -> list[tuple[int, int]]:
    """Token-index windows with a strictly positive stride (terminates)."""
    stride = child_size - overlap
    if stride <= 0:  # Settings validation already forbids this; be safe.
        raise ChunkingError("child chunk overlap must be smaller than child size")
    windows: list[tuple[int, int]] = []
    start = 0
    while start < token_count:
        end = min(start + child_size, token_count)
        windows.append((start, end))
        if end >= token_count:
            break
        start += stride
    return windows


def chunk_blocks(
    blocks: Sequence[ParsedBlock],
    *,
    document_id: str,
    collection_id: str,
    original_filename: str,
    content_hash: str,
    origin: DocumentOrigin,
    settings: Settings,
    parser_version: str,
    tokenizer: WordTokenTokenizer | None = None,
) -> tuple[list[ParentSection], list[Chunk]]:
    """Build deterministic parent sections and child chunks from blocks.

    Raises :class:`ChunkingError` when no block contains any token.
    """
    active_tokenizer = tokenizer or WordTokenTokenizer()
    parents: list[ParentSection] = []
    chunks: list[Chunk] = []

    for block in blocks:
        if not block.text.strip():
            continue
        spans = active_tokenizer.tokenize_spans(block.text)
        if not spans:
            continue
        for slice_start, slice_end in _parent_slices(
            spans, settings.parent_target_size
        ):
            parent_text = block.text[spans[slice_start][1] : spans[slice_end - 1][2]]
            if not parent_text.strip():
                continue
            parent_ordinal = len(parents)
            parent_id = _deterministic_id(document_id, "parent", parent_ordinal)
            parents.append(
                ParentSection(
                    parent_id=parent_id,
                    document_id=document_id,
                    text=parent_text,
                    page_start=block.page_start,
                    page_end=block.page_end,
                    section_title=block.section_title,
                )
            )
            parent_spans = spans[slice_start:slice_end]
            for win_start, win_end in _child_windows(
                len(parent_spans),
                settings.child_chunk_size,
                settings.child_chunk_overlap,
            ):
                child_ordinal = len(chunks)
                child_text = parent_text[
                    parent_spans[win_start][1] - parent_spans[0][1] : parent_spans[
                        win_end - 1
                    ][2]
                    - parent_spans[0][1]
                ]
                if not child_text.strip():
                    continue
                chunks.append(
                    Chunk(
                        chunk_id=_deterministic_id(document_id, "chunk", child_ordinal),
                        document_id=document_id,
                        parent_id=parent_id,
                        collection_id=collection_id,
                        text=child_text,
                        original_filename=original_filename,
                        content_hash=content_hash,
                        parser_version=parser_version,
                        embedding_model=None,
                        index_version=None,
                        origin=origin,
                        page_start=block.page_start,
                        page_end=block.page_end,
                        section_title=block.section_title,
                    )
                )
    if not parents or not chunks:
        raise ChunkingError(
            "no usable text tokens were found to chunk; the document may be "
            "empty or contain only whitespace/punctuation-free filler"
        )
    return parents, chunks

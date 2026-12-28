"""Parent/child chunking tests: determinism, overlap, tokenizer honesty."""

from __future__ import annotations

import pytest

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.ingestion.chunking import (
    ChunkingError,
    WordTokenTokenizer,
    chunk_blocks,
)
from ragbot.ingestion.parser import ParsedBlock

HASH = "cd" * 32


def _settings() -> Settings:
    return Settings.from_env({})


def _chunk(blocks, **overrides):
    kwargs = {
        "document_id": "doc-1",
        "collection_id": "col-1",
        "original_filename": "paper.pdf",
        "content_hash": HASH,
        "origin": DocumentOrigin.UPLOADED,
        "settings": _settings(),
        "parser_version": "pymupdf-v1",
    }
    kwargs.update(overrides)
    return chunk_blocks(blocks, **kwargs)


def test_tokenizer_counts_word_tokens_not_characters() -> None:
    tokenizer = WordTokenTokenizer()
    spans = tokenizer.tokenize_spans("Hello, world!")
    assert [span[0] for span in spans] == ["Hello", ",", "world", "!"]
    assert tokenizer.count_tokens("Hello, world!") == 4
    # Whitespace is not a token, however much of it there is.
    assert tokenizer.count_tokens("one" + " " * 5000 + "two") == 2


def test_parent_child_relationships_sections_and_pages() -> None:
    blocks = [
        ParsedBlock(
            text="Intro " + "alpha " * 10,
            page_start=1,
            page_end=1,
            section_title="Introduction",
        ),
        ParsedBlock(
            text="Methods " + "beta " * 10,
            page_start=2,
            page_end=2,
            section_title="Methods",
        ),
    ]
    parents, chunks = _chunk(blocks)
    assert len(parents) == 2
    parent_ids = {parent.parent_id for parent in parents}
    assert {chunk.parent_id for chunk in chunks} <= parent_ids
    assert [(p.page_start, p.section_title) for p in parents] == [
        (1, "Introduction"),
        (2, "Methods"),
    ]
    assert all(chunk.embedding_model is None for chunk in chunks)
    assert all(chunk.index_version is None for chunk in chunks)
    assert all(chunk.page_start in (1, 2) for chunk in chunks)


def test_chunking_is_deterministic() -> None:
    blocks = [ParsedBlock(text=" ".join(f"w{i}" for i in range(800)))]
    first_parents, first_chunks = _chunk(blocks)
    second_parents, second_chunks = _chunk(blocks)
    assert first_parents == second_parents
    assert first_chunks == second_chunks


def test_overlap_windows_terminate_with_expected_token_counts() -> None:
    tokenizer = WordTokenTokenizer()
    text = " ".join(f"w{i}" for i in range(1000))
    parents, chunks = _chunk([ParsedBlock(text=text)])
    assert len(parents) == 1  # 1000 tokens < 1200 parent target
    assert [tokenizer.count_tokens(c.text) for c in chunks] == [350, 350, 350, 100]
    assert chunks[0].text.startswith("w0 ")
    assert chunks[1].text.startswith("w300 ")
    assert chunks[2].text.startswith("w600 ")
    assert chunks[3].text.startswith("w900 ")
    assert chunks[3].text.endswith("w999")


def test_oversized_block_splits_into_multiple_parents() -> None:
    tokenizer = WordTokenTokenizer()
    text = " ".join(f"t{i}" for i in range(2500))
    parents, chunks = _chunk([ParsedBlock(text=text)])
    assert [tokenizer.count_tokens(p.text) for p in parents] == [1200, 1200, 100]
    assert len(chunks) == 9  # 4 + 4 + 1 child windows


def test_whitespace_heavy_input_terminates_with_tiny_chunks() -> None:
    blocks = [ParsedBlock(text="alpha" + " " * 100_000 + "beta")]
    parents, chunks = _chunk(blocks)
    assert len(parents) == 1
    assert len(chunks) == 1
    assert "alpha" in chunks[0].text and "beta" in chunks[0].text


@pytest.mark.parametrize(
    "blocks",
    [
        [],
        [ParsedBlock(text="   \n\t  ")],
        [ParsedBlock(text=""), ParsedBlock(text="   ")],
    ],
)
def test_empty_or_whitespace_only_blocks_rejected(blocks) -> None:
    with pytest.raises(ChunkingError):
        _chunk(blocks)


def test_blank_blocks_are_skipped_when_real_text_exists() -> None:
    blocks = [
        ParsedBlock(text="   "),
        ParsedBlock(text="real content here", page_start=4, page_end=4),
    ]
    parents, chunks = _chunk(blocks)
    assert len(parents) == 1
    assert chunks[0].page_start == 4
    assert all(chunk.text.strip() for chunk in chunks)

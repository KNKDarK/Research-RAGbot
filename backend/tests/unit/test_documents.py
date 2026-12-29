"""Unit tests for framework-neutral document models."""

from __future__ import annotations

import pytest

from ragbot.documents import (
    Chunk,
    DocumentBlock,
    DocumentOrigin,
    ParentSection,
    legacy_page_to_display,
)

VALID_HASH = "ab" * 32


def _chunk(**overrides: object) -> Chunk:
    kwargs: dict[str, object] = {
        "chunk_id": "chunk-1",
        "document_id": "doc-1",
        "parent_id": "parent-1",
        "collection_id": "collection-1",
        "text": "The evaluated method improves retrieval recall.",
        "original_filename": "paper.pdf",
        "content_hash": VALID_HASH,
        "parser_version": "pymupdf-1",
        "embedding_model": "bge-m3",
        "index_version": "idx-1",
        "origin": DocumentOrigin.UPLOADED,
        "page_start": 3,
        "page_end": 4,
        "section_title": "Experiments",
    }
    kwargs.update(overrides)
    return Chunk(**kwargs)  # type: ignore[arg-type]


def test_chunk_happy_path_retains_readme_metadata() -> None:
    chunk = _chunk(content_hash=VALID_HASH.upper(), bbox=(0.0, 1.0, 10.0, 20.0))
    assert chunk.content_hash == VALID_HASH  # normalised to lowercase
    assert chunk.page_range == (3, 4)
    assert chunk.bbox == (0.0, 1.0, 10.0, 20.0)
    assert chunk.embedding_model == "bge-m3"
    assert chunk.index_version == "idx-1"


def test_chunk_pageless_source_has_no_page_range() -> None:
    chunk = _chunk(page_start=None, page_end=None)
    assert chunk.page_range is None


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"content_hash": "xyz"}, "content_hash"),
        ({"content_hash": "ab" * 31}, "content_hash"),
        ({"page_start": 0, "page_end": 0}, "page_start"),
        ({"page_start": 5, "page_end": 4}, "page_end"),
        ({"page_start": 3, "page_end": None}, "together"),
        ({"text": "   "}, "text"),
        ({"chunk_id": ""}, "chunk_id"),
        ({"embedding_model": " "}, "embedding_model"),
        ({"original_filename": "../paper.pdf"}, "original_filename"),
        ({"original_filename": "papers/paper.pdf"}, "original_filename"),
        ({"bbox": (10.0, 0.0, 1.0, 2.0)}, "bbox"),
        ({"bbox": (0.0, 0.0, 1.0)}, "bbox"),
    ],
)
def test_chunk_rejects_invalid_metadata(
    overrides: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _chunk(**overrides)


def test_legacy_origin_mapping_and_rejection() -> None:
    assert DocumentOrigin.from_legacy("preloaded") is DocumentOrigin.PRELOADED
    assert DocumentOrigin.from_legacy(" Uploaded ") is DocumentOrigin.UPLOADED
    with pytest.raises(ValueError, match="unknown document origin"):
        DocumentOrigin.from_legacy("remote")


def test_legacy_page_conversion_happens_once() -> None:
    assert legacy_page_to_display(None) is None
    assert legacy_page_to_display(0) == 1
    assert legacy_page_to_display(6) == 7
    with pytest.raises(ValueError, match=">= 0"):
        legacy_page_to_display(-1)
    with pytest.raises(TypeError, match="int or None"):
        legacy_page_to_display("6")  # type: ignore[arg-type]

    block = DocumentBlock.from_legacy_page(
        "Findings text",
        "paper.pdf",
        6,
        section_title="Results",
        origin=DocumentOrigin.from_legacy("uploaded"),
    )
    assert block.page_start == 7
    assert block.page_end == 7
    assert block.origin is DocumentOrigin.UPLOADED


def test_document_block_and_parent_section_validation() -> None:
    with pytest.raises(ValueError, match="text"):
        DocumentBlock(text="", original_filename="paper.pdf")
    with pytest.raises(ValueError, match="page_start"):
        DocumentBlock(text="x", original_filename="paper.pdf", page_start=0, page_end=0)

    parent = ParentSection(
        parent_id="parent-1",
        document_id="doc-1",
        text="Parent text",
        page_start=1,
        page_end=9,
    )
    assert parent.section_title is None
    with pytest.raises(ValueError, match="document_id"):
        ParentSection(parent_id="p", document_id="", text="x")

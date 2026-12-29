"""Framework-neutral document models (Roadmap Phase 1 extraction).

The legacy ``engine.py`` passes LangChain ``Document`` objects whose
metadata uses ``source``/``source_file``, ``source_type``
(``"preloaded"``/``"uploaded"``), and a 0-based ``page`` index. These
models extract that information into typed, provider-neutral values for
the target backend, with two deliberate corrections:

* Page ranges are stored **1-based** (the page number shown to users
  and used in citations). Use :func:`legacy_page_to_display` /
  ``DocumentBlock.from_legacy_page`` when migrating legacy metadata so
  the conversion happens exactly once and is tested.
* Original filenames are stored as bare basenames (no directories), so
  a stored model can never smuggle a path-traversal payload into the
  later content-addressed file store.

No LangChain, parser, or storage dependency lives here. Parsing
(PyMuPDF/Docling) and chunking are later ingestion phases; this module
only defines and validates the data they will produce.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

__all__ = [
    "Chunk",
    "DocumentBlock",
    "DocumentOrigin",
    "ParentSection",
    "legacy_page_to_display",
]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

BoundingBox = tuple[float, float, float, float]


class DocumentOrigin(StrEnum):
    """Where a document came from; values match legacy ``source_type``."""

    PRELOADED = "preloaded"
    UPLOADED = "uploaded"

    @classmethod
    def from_legacy(cls, value: str) -> DocumentOrigin:
        """Map a legacy ``source_type`` string, rejecting unknown values."""
        try:
            return cls(value.strip().lower())
        except ValueError as exc:
            raise ValueError(
                "unknown document origin "
                f"{value!r}; expected one of {sorted(o.value for o in cls)}"
            ) from exc


def legacy_page_to_display(page_index: int | None) -> int | None:
    """Convert a legacy 0-based page index to a 1-based page number."""
    if page_index is None:
        return None
    if isinstance(page_index, bool) or not isinstance(page_index, int):
        raise TypeError(f"page index must be an int or None, got {page_index!r}")
    if page_index < 0:
        raise ValueError(f"page index must be >= 0, got {page_index}")
    return page_index + 1


def _check_page_range(page_start: int | None, page_end: int | None) -> None:
    if (page_start is None) != (page_end is None):
        raise ValueError(
            "page_start and page_end must be supplied together (both pages or neither)"
        )
    if page_start is None or page_end is None:
        return
    for name, page in (("page_start", page_start), ("page_end", page_end)):
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            raise ValueError(f"{name} must be a 1-based page number >= 1, got {page!r}")
    if page_end < page_start:
        raise ValueError(f"page_end ({page_end}) must be >= page_start ({page_start})")


def _check_non_empty(field: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _check_filename(value: str) -> str:
    name = _check_non_empty("original_filename", value)
    if Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError(
            "original_filename must be a bare filename without directory "
            f"components, got {value!r}"
        )
    return name


def _check_bbox(value: BoundingBox | None) -> BoundingBox | None:
    if value is None:
        return None
    if len(value) != 4:
        raise ValueError(
            f"bbox must have 4 coordinates (x0, y0, x1, y1), got {value!r}"
        )
    x0, y0, x1, y1 = (float(coord) for coord in value)
    if x1 < x0 or y1 < y0:
        raise ValueError(f"bbox must satisfy x0 <= x1 and y0 <= y1, got {value!r}")
    return (x0, y0, x1, y1)


@dataclass(frozen=True)
class DocumentBlock:
    """One page-aware block of extracted document text."""

    text: str
    original_filename: str
    page_start: int | None = None
    page_end: int | None = None
    section_title: str | None = None
    origin: DocumentOrigin = DocumentOrigin.PRELOADED

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", _check_non_empty("text", self.text))
        object.__setattr__(
            self, "original_filename", _check_filename(self.original_filename)
        )
        _check_page_range(self.page_start, self.page_end)
        if self.section_title is not None:
            object.__setattr__(
                self, "section_title", self.section_title.strip() or None
            )
        object.__setattr__(self, "origin", DocumentOrigin(self.origin))

    @classmethod
    def from_legacy_page(
        cls,
        text: str,
        original_filename: str,
        legacy_page_index: int | None,
        *,
        section_title: str | None = None,
        origin: DocumentOrigin = DocumentOrigin.PRELOADED,
    ) -> DocumentBlock:
        """Build a block from legacy metadata with a 0-based page index."""
        page = legacy_page_to_display(legacy_page_index)
        return cls(
            text=text,
            original_filename=original_filename,
            page_start=page,
            page_end=page,
            section_title=section_title,
            origin=origin,
        )


@dataclass(frozen=True)
class ParentSection:
    """A larger parent section that child chunks refer back to."""

    parent_id: str
    document_id: str
    text: str
    page_start: int | None = None
    page_end: int | None = None
    section_title: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "parent_id", _check_non_empty("parent_id", self.parent_id)
        )
        object.__setattr__(
            self, "document_id", _check_non_empty("document_id", self.document_id)
        )
        object.__setattr__(self, "text", _check_non_empty("text", self.text))
        _check_page_range(self.page_start, self.page_end)
        if self.section_title is not None:
            object.__setattr__(
                self, "section_title", self.section_title.strip() or None
            )


@dataclass(frozen=True)
class Chunk:
    """A retrievable child chunk with the metadata the README requires.

    ``content_hash`` is the SHA-256 hex digest of the original file
    (computed by the later ingestion phase); it is validated here so a
    chunk can never be modelled against a malformed or mixed hash.
    Vectors and index storage are later phases and are not modelled here;
    ``embedding_model``/``index_version`` stay ``None`` until the
    embedding/indexing phase assigns them, so a pre-indexing chunk can
    never silently claim membership of an index that does not exist yet.
    """

    chunk_id: str
    document_id: str
    parent_id: str
    collection_id: str
    text: str
    original_filename: str
    content_hash: str
    parser_version: str
    # ``None`` until the embedding/indexing phase assigns them (Phase 2
    # chunks are parsed+stored but not yet embedded or indexed).
    embedding_model: str | None
    index_version: str | None
    origin: DocumentOrigin
    page_start: int | None = None
    page_end: int | None = None
    section_title: str | None = None
    bbox: BoundingBox | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "chunk_id",
            "document_id",
            "parent_id",
            "collection_id",
            "parser_version",
        ):
            object.__setattr__(
                self,
                field_name,
                _check_non_empty(field_name, getattr(self, field_name)),
            )
        for field_name in ("embedding_model", "index_version"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(
                    self, field_name, _check_non_empty(field_name, value)
                )
        object.__setattr__(self, "text", _check_non_empty("text", self.text))
        object.__setattr__(
            self, "original_filename", _check_filename(self.original_filename)
        )

        digest = self.content_hash.strip().lower()
        if not _SHA256_RE.match(digest):
            raise ValueError(
                "content_hash must be a 64-character SHA-256 hex digest, "
                f"got {self.content_hash!r}"
            )
        object.__setattr__(self, "content_hash", digest)

        object.__setattr__(self, "origin", DocumentOrigin(self.origin))
        _check_page_range(self.page_start, self.page_end)
        if self.section_title is not None:
            object.__setattr__(
                self, "section_title", self.section_title.strip() or None
            )
        object.__setattr__(self, "bbox", _check_bbox(self.bbox))

    @property
    def page_range(self) -> tuple[int, int] | None:
        """1-based ``(page_start, page_end)`` or ``None`` for pageless sources."""
        if self.page_start is None or self.page_end is None:
            return None
        return (self.page_start, self.page_end)

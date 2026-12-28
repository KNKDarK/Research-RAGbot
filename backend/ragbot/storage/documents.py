"""Document/parent/chunk persistence.

A document created here is always ``queued``: saying "ready" requires
walking the full state machine in :mod:`ragbot.storage.states`, never
just inserting a row. ``create_document_with_content`` inserts a
document plus its parent sections and chunks in ONE transaction, which
is the atomic unit the later ingestion worker will use (a partially
written document can never become ready).
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from typing import Any

from ragbot.documents import Chunk, DocumentOrigin, ParentSection
from ragbot.storage.database import Database, utc_now_iso
from ragbot.storage.records import (
    ChunkRecord,
    DocumentRecord,
    PaperMetadataRecord,
    ParentSectionRecord,
)
from ragbot.storage.states import (
    DocumentStatus,
    validate_document_transition,
)

__all__ = ["DocumentRepository"]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _normalise_hash(content_hash: str) -> str:
    digest = content_hash.strip().lower()
    if not _SHA256_RE.match(digest):
        raise ValueError(
            "content_hash must be a 64-character SHA-256 hex digest, "
            f"got {content_hash!r}"
        )
    return digest


def _check_filename(original_filename: str) -> str:
    name = original_filename.strip()
    if not name or "/" in name or "\\" in name:
        raise ValueError(
            "original_filename must be a bare filename without directory "
            f"components, got {original_filename!r}"
        )
    return name


class DocumentRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    # -- documents ----------------------------------------------------------

    def create_document(
        self,
        *,
        document_id: str,
        collection_id: str,
        original_filename: str,
        content_hash: str,
        origin: DocumentOrigin | str,
        storage_path: str | None = None,
        parser_version: str | None = None,
        chunker_version: str | None = None,
        embedding_model: str | None = None,
        index_version: str | None = None,
        page_count: int | None = None,
    ) -> DocumentRecord:
        """Insert a new document in ``queued`` state (only possible start)."""
        with self._database.connection() as conn:
            with self._database.transaction(conn):
                self._insert_document(
                    conn,
                    document_id=document_id,
                    collection_id=collection_id,
                    original_filename=original_filename,
                    content_hash=content_hash,
                    origin=origin,
                    storage_path=storage_path,
                    parser_version=parser_version,
                    chunker_version=chunker_version,
                    embedding_model=embedding_model,
                    index_version=index_version,
                    page_count=page_count,
                )
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return DocumentRecord.from_row(row)

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return DocumentRecord.from_row(row) if row is not None else None

    def list_documents(
        self,
        *,
        collection_id: str | None = None,
        status: DocumentStatus | str | None = None,
        limit: int = 100,
    ) -> list[DocumentRecord]:
        if limit <= 0:
            raise ValueError("limit must be > 0")
        clauses: list[str] = []
        params: list[object] = []
        if collection_id is not None:
            clauses.append("collection_id = ?")
            params.append(collection_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(str(DocumentStatus(status).value))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._database.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM documents {where} ORDER BY created_at, id LIMIT ?",
                (*params, limit),
            ).fetchall()
        return [DocumentRecord.from_row(row) for row in rows]

    def transition_status(
        self,
        document_id: str,
        target: DocumentStatus | str,
        *,
        error_message: str | None = None,
    ) -> DocumentRecord:
        """Move a document along the state machine; failures must say why."""
        target_status = DocumentStatus(target)
        with self._database.connection() as conn:
            with self._database.transaction(conn):
                row = conn.execute(
                    "SELECT status FROM documents WHERE id = ?", (document_id,)
                ).fetchone()
                if row is None:
                    raise LookupError(f"document {document_id!r} not found")
                current = DocumentStatus(row["status"])
                validate_document_transition(current, target_status)
                if target_status is DocumentStatus.FAILED and not (
                    error_message and error_message.strip()
                ):
                    raise ValueError(
                        "transitioning a document to failed requires error_message"
                    )
                new_error = (
                    error_message.strip()
                    if target_status is DocumentStatus.FAILED and error_message
                    else None
                )
                cursor = conn.execute(
                    "UPDATE documents SET status = ?, error_message = ?, "
                    "updated_at = ? WHERE id = ? AND status = ?",
                    (
                        target_status.value,
                        new_error,
                        utc_now_iso(),
                        document_id,
                        current.value,
                    ),
                )
                if cursor.rowcount != 1:
                    raise InvalidStateTransitionRace(document_id, current)
            updated = conn.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return DocumentRecord.from_row(updated)

    # -- paper metadata ------------------------------------------------------

    def set_paper_metadata(
        self,
        document_id: str,
        *,
        title: str | None = None,
        authors: Sequence[str] = (),
        year: int | None = None,
        doi: str | None = None,
        venue: str | None = None,
        abstract: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> PaperMetadataRecord:
        with self._database.connection() as conn:
            with self._database.transaction(conn):
                conn.execute(
                    "INSERT INTO paper_metadata (document_id, title, authors_json, "
                    "year, doi, venue, abstract, metadata_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(document_id) DO UPDATE SET "
                    "title = excluded.title, authors_json = excluded.authors_json, "
                    "year = excluded.year, doi = excluded.doi, "
                    "venue = excluded.venue, abstract = excluded.abstract, "
                    "metadata_json = excluded.metadata_json",
                    (
                        document_id,
                        title,
                        json.dumps(list(authors)),
                        year,
                        doi,
                        venue,
                        abstract,
                        json.dumps(dict(metadata or {})),
                    ),
                )
            row = conn.execute(
                "SELECT * FROM paper_metadata WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return PaperMetadataRecord.from_row(row)

    def get_paper_metadata(self, document_id: str) -> PaperMetadataRecord | None:
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT * FROM paper_metadata WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return PaperMetadataRecord.from_row(row) if row is not None else None

    # -- parents / chunks -----------------------------------------------------

    def create_parent_section(
        self, parent: ParentSection, *, ordinal: int
    ) -> ParentSectionRecord:
        with self._database.connection() as conn:
            with self._database.transaction(conn):
                self._insert_parent(conn, parent, ordinal)
            row = conn.execute(
                "SELECT * FROM parent_sections WHERE id = ?", (parent.parent_id,)
            ).fetchone()
        return ParentSectionRecord.from_row(row)

    def create_chunk(
        self, chunk: Chunk, *, ordinal: int, chunker_version: str
    ) -> ChunkRecord:
        with self._database.connection() as conn:
            with self._database.transaction(conn):
                self._insert_chunk(
                    conn, chunk, ordinal=ordinal, chunker_version=chunker_version
                )
            row = conn.execute(
                "SELECT * FROM chunks WHERE id = ?", (chunk.chunk_id,)
            ).fetchone()
        return ChunkRecord.from_row(row)

    def create_document_with_content(
        self,
        *,
        document_id: str,
        collection_id: str,
        original_filename: str,
        content_hash: str,
        origin: DocumentOrigin | str,
        parents: Sequence[ParentSection] = (),
        chunks: Sequence[Chunk] = (),
        chunker_version: str,
        storage_path: str | None = None,
        parser_version: str | None = None,
        embedding_model: str | None = None,
        index_version: str | None = None,
        page_count: int | None = None,
    ) -> DocumentRecord:
        """Atomically insert document + parents + chunks (ordinals = order).

        Chunk metadata describing *this* document (document/collection/
        filename/hash/origin) must agree with the document arguments;
        disagreements are rejected before anything is written.
        """
        digest = _normalise_hash(content_hash)
        for chunk in chunks:
            if chunk.document_id != document_id:
                raise ValueError(
                    f"chunk {chunk.chunk_id!r} belongs to document "
                    f"{chunk.document_id!r}, not {document_id!r}"
                )
            if chunk.collection_id != collection_id:
                raise ValueError(
                    f"chunk {chunk.chunk_id!r} collection_id disagrees with document"
                )
            if chunk.original_filename != original_filename:
                raise ValueError(
                    f"chunk {chunk.chunk_id!r} original_filename disagrees with document"
                )
            if chunk.content_hash != digest:
                raise ValueError(
                    f"chunk {chunk.chunk_id!r} content_hash disagrees with document"
                )
        for parent in parents:
            if parent.document_id != document_id:
                raise ValueError(
                    f"parent {parent.parent_id!r} belongs to document "
                    f"{parent.document_id!r}, not {document_id!r}"
                )
        with self._database.connection() as conn:
            with self._database.transaction(conn):
                self._insert_document(
                    conn,
                    document_id=document_id,
                    collection_id=collection_id,
                    original_filename=original_filename,
                    content_hash=digest,
                    origin=origin,
                    storage_path=storage_path,
                    parser_version=parser_version,
                    chunker_version=chunker_version,
                    embedding_model=embedding_model,
                    index_version=index_version,
                    page_count=page_count,
                )
                for ordinal, parent in enumerate(parents):
                    self._insert_parent(conn, parent, ordinal)
                for ordinal, chunk in enumerate(chunks):
                    self._insert_chunk(
                        conn, chunk, ordinal=ordinal, chunker_version=chunker_version
                    )
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return DocumentRecord.from_row(row)

    # -- internals ------------------------------------------------------------

    def _insert_document(
        self,
        conn: sqlite3.Connection,
        *,
        document_id: str,
        collection_id: str,
        original_filename: str,
        content_hash: str,
        origin: DocumentOrigin | str,
        storage_path: str | None,
        parser_version: str | None,
        chunker_version: str | None,
        embedding_model: str | None,
        index_version: str | None,
        page_count: int | None,
    ) -> None:
        now = utc_now_iso()
        conn.execute(
            "INSERT INTO documents (id, collection_id, original_filename, "
            "content_hash, storage_path, origin, status, parser_version, "
            "chunker_version, embedding_model, index_version, page_count, "
            "error_message, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?, NULL, ?, ?)",
            (
                document_id,
                collection_id,
                _check_filename(original_filename),
                _normalise_hash(content_hash),
                storage_path,
                DocumentOrigin(origin).value,
                parser_version,
                chunker_version,
                embedding_model,
                index_version,
                page_count,
                now,
                now,
            ),
        )

    def _insert_parent(
        self, conn: sqlite3.Connection, parent: ParentSection, ordinal: int
    ) -> None:
        conn.execute(
            "INSERT INTO parent_sections (id, document_id, ordinal, "
            "section_title, page_start, page_end, text, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                parent.parent_id,
                parent.document_id,
                ordinal,
                parent.section_title,
                parent.page_start,
                parent.page_end,
                parent.text,
                utc_now_iso(),
            ),
        )

    def _insert_chunk(
        self,
        conn: sqlite3.Connection,
        chunk: Chunk,
        *,
        ordinal: int,
        chunker_version: str,
    ) -> None:
        bbox = chunk.bbox or (None, None, None, None)
        conn.execute(
            "INSERT INTO chunks (id, document_id, parent_id, collection_id, "
            "ordinal, text, original_filename, content_hash, section_title, "
            "page_start, page_end, parser_version, chunker_version, "
            "embedding_model, index_version, origin, "
            "bbox_x0, bbox_y0, bbox_x1, bbox_y1, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                chunk.chunk_id,
                chunk.document_id,
                chunk.parent_id,
                chunk.collection_id,
                ordinal,
                chunk.text,
                chunk.original_filename,
                chunk.content_hash,
                chunk.section_title,
                chunk.page_start,
                chunk.page_end,
                chunk.parser_version,
                chunker_version,
                chunk.embedding_model,
                chunk.index_version,
                chunk.origin.value,
                bbox[0],
                bbox[1],
                bbox[2],
                bbox[3],
                utc_now_iso(),
            ),
        )


class InvalidStateTransitionRace(RuntimeError):
    """Internal: a conditional UPDATE lost a race (status changed under us)."""

    def __init__(self, document_id: str, current: DocumentStatus) -> None:
        super().__init__(
            f"document {document_id!r} status changed concurrently "
            f"(was {current.value!r} when read)"
        )

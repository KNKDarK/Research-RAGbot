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
from ragbot.storage.jobs import _insert_job_row
from ragbot.storage.records import (
    ChunkRecord,
    DocumentRecord,
    IngestionJobRecord,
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
        with self._database.connection() as conn, self._database.transaction(conn):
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

    def get_by_content_hash(self, content_hash: str) -> DocumentRecord | None:
        """Exact-duplicate lookup: content hash is unique across documents."""
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE content_hash = ?",
                (_normalise_hash(content_hash),),
            ).fetchone()
        return DocumentRecord.from_row(row) if row is not None else None

    def create_document_and_job(
        self,
        *,
        document_id: str,
        collection_id: str,
        original_filename: str,
        content_hash: str,
        origin: DocumentOrigin | str,
        job_id: str,
        job_kind: str = "ingest",
        job_metadata: Mapping[str, Any] | None = None,
        storage_path: str | None = None,
        parser_version: str | None = None,
        chunker_version: str | None = None,
        embedding_model: str | None = None,
        index_version: str | None = None,
        page_count: int | None = None,
    ) -> tuple[DocumentRecord, IngestionJobRecord]:
        """Insert document + its first ingestion job in ONE transaction.

        An import that crashes between the two inserts would otherwise
        leave either an orphan queued document with no job or a job
        pointing nowhere; this is the atomic unit import uses.
        """
        if job_kind not in {"ingest", "reindex"}:
            raise ValueError(
                f"job_kind must be 'ingest' or 'reindex', got {job_kind!r}"
            )
        now = utc_now_iso()
        with self._database.connection() as conn, self._database.transaction(conn):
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
            _insert_job_row(
                conn,
                job_id=job_id,
                kind=job_kind,
                document_id=document_id,
                metadata=job_metadata,
                now=now,
            )
            document_row = conn.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            job_row = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE id = ?", (job_id,)
            ).fetchone()
            return DocumentRecord.from_row(document_row), IngestionJobRecord.from_row(
                job_row
            )

    def list_documents(
        self,
        *,
        collection_id: str | None = None,
        status: DocumentStatus | str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DocumentRecord]:
        if limit <= 0:
            raise ValueError("limit must be > 0")
        if offset < 0:
            raise ValueError("offset must be >= 0")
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
                f"SELECT * FROM documents {where} ORDER BY created_at, id "
                "LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
        return [DocumentRecord.from_row(row) for row in rows]

    def count_documents(self, *, status: DocumentStatus | str | None = None) -> int:
        clauses: list[str] = []
        params: list[object] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(str(DocumentStatus(status).value))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._database.connection() as conn:
            row = conn.execute(
                f"SELECT COUNT(*) FROM documents {where}", params
            ).fetchone()
        return int(row[0])

    def count_chunks(self, *, index_version: str | None = None) -> int:
        """Total chunks, or only those stamped with one index version."""
        with self._database.connection() as conn:
            if index_version is None:
                row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) FROM chunks WHERE index_version = ?",
                    (index_version,),
                ).fetchone()
        return int(row[0])

    def transition_status(
        self,
        document_id: str,
        target: DocumentStatus | str,
        *,
        error_message: str | None = None,
    ) -> DocumentRecord:
        """Move a document along the state machine; failures must say why."""
        target_status = DocumentStatus(target)
        with self._database.connection() as conn, self._database.transaction(conn):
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

    def complete_indexing(
        self,
        document_id: str,
        *,
        embedding_model: str,
        index_version: str,
    ) -> DocumentRecord:
        """Stamp embedding/index metadata and move ``indexing -> ready``.

        One transaction: the document row and all its chunk rows are
        stamped and the document transitions in the same commit, so a
        crash cannot leave a ready document with unstamped chunks (or
        vice versa). Callers must have *verified* the vectors exist in
        the active index before calling — this method is the SQLite
        half of "ready"; Qdrant verification is the caller's job.
        """
        if not embedding_model.strip() or not index_version.strip():
            raise ValueError("embedding_model and index_version must be non-empty")
        now = utc_now_iso()
        with self._database.connection() as conn, self._database.transaction(conn):
            row = conn.execute(
                "SELECT status FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            if row is None:
                raise LookupError(f"document {document_id!r} not found")
            current = DocumentStatus(row["status"])
            validate_document_transition(current, DocumentStatus.READY)
            cursor = conn.execute(
                "UPDATE documents SET status = 'ready', embedding_model = ?, "
                "index_version = ?, error_message = NULL, updated_at = ? "
                "WHERE id = ? AND status = ?",
                (embedding_model, index_version, now, document_id, current.value),
            )
            if cursor.rowcount != 1:
                raise InvalidStateTransitionRace(document_id, current)
            conn.execute(
                "UPDATE chunks SET embedding_model = ?, index_version = ? "
                "WHERE document_id = ?",
                (embedding_model, index_version, document_id),
            )
            updated = conn.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            return DocumentRecord.from_row(updated)

    def restamp_index_metadata(
        self,
        *,
        from_index_version: str,
        embedding_model: str,
        index_version: str,
    ) -> tuple[int, int]:
        """Re-point ready documents/chunks from one index version to another.

        Used by index rebuild activation: after the alias switch and
        manifest activation, every previously-ready document and its
        chunks are restamped to the new version/model in one
        transaction. Idempotent — rows already on the new version are
        untouched, so a crashed activation can simply be re-run.
        Returns ``(documents_restamped, chunks_restamped)``.
        """
        now = utc_now_iso()
        with self._database.connection() as conn, self._database.transaction(conn):
            doc_cursor = conn.execute(
                "UPDATE documents SET embedding_model = ?, index_version = ?, "
                "updated_at = ? WHERE index_version = ? AND status = 'ready'",
                (embedding_model, index_version, now, from_index_version),
            )
            chunk_cursor = conn.execute(
                "UPDATE chunks SET embedding_model = ?, index_version = ? "
                "WHERE index_version = ?",
                (embedding_model, index_version, from_index_version),
            )
        return int(doc_cursor.rowcount), int(chunk_cursor.rowcount)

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
        with self._database.connection() as conn, self._database.transaction(conn):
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
        with self._database.connection() as conn, self._database.transaction(conn):
            self._insert_parent(conn, parent, ordinal)
            row = conn.execute(
                "SELECT * FROM parent_sections WHERE id = ?", (parent.parent_id,)
            ).fetchone()
            return ParentSectionRecord.from_row(row)

    def create_chunk(
        self, chunk: Chunk, *, ordinal: int, chunker_version: str
    ) -> ChunkRecord:
        with self._database.connection() as conn, self._database.transaction(conn):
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
        with self._database.connection() as conn, self._database.transaction(conn):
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

    # -- content replacement + listing (Phase 2 worker) ------------------------

    def replace_document_content(
        self,
        document_id: str,
        *,
        parents: Sequence[ParentSection],
        chunks: Sequence[Chunk],
        chunker_version: str,
        parser_version: str | None = None,
        page_count: int | None = None,
    ) -> tuple[int, int]:
        """Atomically replace a document's parents/chunks; returns counts.

        Deleting parents cascades to their chunks, then the new set is
        inserted — all in one transaction, so a crash mid-write leaves
        either the old content or the new content, never a mixture.
        This is what makes worker retries idempotent (deterministic
        IDs from the chunker make re-runs converge to the same rows).
        """
        for parent in parents:
            if parent.document_id != document_id:
                raise ValueError(
                    f"parent {parent.parent_id!r} does not belong to {document_id!r}"
                )
        for chunk in chunks:
            if chunk.document_id != document_id:
                raise ValueError(
                    f"chunk {chunk.chunk_id!r} does not belong to {document_id!r}"
                )
        with self._database.connection() as conn, self._database.transaction(conn):
            conn.execute(
                "DELETE FROM parent_sections WHERE document_id = ?",
                (document_id,),
            )
            # Chunks without a parent are not covered by the cascade.
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            for ordinal, parent in enumerate(parents):
                self._insert_parent(conn, parent, ordinal)
            for ordinal, chunk in enumerate(chunks):
                self._insert_chunk(
                    conn, chunk, ordinal=ordinal, chunker_version=chunker_version
                )
            cursor = conn.execute(
                "UPDATE documents SET parser_version = COALESCE(?, parser_version), "
                "chunker_version = ?, page_count = COALESCE(?, page_count), "
                "updated_at = ? WHERE id = ?",
                (
                    parser_version,
                    chunker_version,
                    page_count,
                    utc_now_iso(),
                    document_id,
                ),
            )
            if cursor.rowcount != 1:
                raise LookupError(f"document {document_id!r} not found")
        return len(parents), len(chunks)

    def list_parent_sections(self, document_id: str) -> list[ParentSectionRecord]:
        with self._database.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM parent_sections WHERE document_id = ? ORDER BY ordinal",
                (document_id,),
            ).fetchall()
        return [ParentSectionRecord.from_row(row) for row in rows]

    def list_chunks(self, document_id: str, *, limit: int = 10000) -> list[ChunkRecord]:
        if limit <= 0:
            raise ValueError("limit must be > 0")
        with self._database.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE document_id = ? ORDER BY ordinal LIMIT ?",
                (document_id, limit),
            ).fetchall()
        return [ChunkRecord.from_row(row) for row in rows]

    def content_counts(self, document_id: str) -> tuple[int, int]:
        """Measured (parent_count, chunk_count) for status reporting."""
        with self._database.connection() as conn:
            parents = conn.execute(
                "SELECT COUNT(*) FROM parent_sections WHERE document_id = ?",
                (document_id,),
            ).fetchone()[0]
            chunks = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE document_id = ?", (document_id,)
            ).fetchone()[0]
        return int(parents), int(chunks)

    def get_parent_section(self, parent_id: str) -> ParentSectionRecord | None:
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT * FROM parent_sections WHERE id = ?", (parent_id,)
            ).fetchone()
        return ParentSectionRecord.from_row(row) if row is not None else None

    def get_chunks_by_ids(self, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]:
        """Fetch chunks by id (bounded IN lookup for retrieval joining)."""
        unique = list(dict.fromkeys(chunk_ids))
        if not unique:
            return {}
        if len(unique) > 1000:
            raise ValueError("get_chunks_by_ids accepts at most 1000 ids")
        placeholders = ", ".join("?" for _ in unique)
        with self._database.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE id IN ({placeholders})", unique
            ).fetchall()
        return {row["id"]: ChunkRecord.from_row(row) for row in rows}

    def lexical_search(
        self,
        match_query: str,
        *,
        index_version: str,
        document_ids: Sequence[str] | None = None,
        origin: DocumentOrigin | str | None = None,
        limit: int = 30,
    ) -> list[tuple[str, float]]:
        """BM25-ranked ``(chunk_id, score)`` hits over the FTS5 index.

        ``match_query`` must be a safely-quoted FTS5 MATCH expression
        built by the retrieval layer from raw user text — never raw
        user input. Visibility is enforced in SQL: only chunks of
        ``ready`` documents stamped with ``index_version`` can hit,
        optionally narrowed by document ids (empty list matches
        nothing — it never broadens scope) and origin. Best rank
        first; ``chunks_fts.rowid`` is the deterministic tiebreak.
        """
        if not match_query.strip() or limit <= 0:
            return []
        if document_ids is not None and len(document_ids) == 0:
            return []
        clauses = [
            "chunks_fts MATCH ?",
            "documents.status = 'ready'",
            "chunks.index_version = ?",
        ]
        params: list[object] = [match_query, index_version]
        if document_ids:
            unique_ids = list(dict.fromkeys(document_ids))
            clauses.append(
                f"chunks.document_id IN ({', '.join('?' for _ in unique_ids)})"
            )
            params.extend(unique_ids)
        if origin is not None:
            clauses.append("chunks.origin = ?")
            params.append(DocumentOrigin(origin).value)
        params.append(limit)
        with self._database.connection() as conn:
            rows = conn.execute(
                "SELECT chunks.id AS chunk_id, bm25(chunks_fts) AS score "
                "FROM chunks_fts "
                "JOIN chunks ON chunks.rowid = chunks_fts.rowid "
                "JOIN documents ON documents.id = chunks.document_id "
                f"WHERE {' AND '.join(clauses)} "
                "ORDER BY score, chunks_fts.rowid LIMIT ?",
                params,
            ).fetchall()
        return [(str(row["chunk_id"]), float(row["score"])) for row in rows]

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

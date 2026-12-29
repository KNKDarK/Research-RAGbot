"""Phase 2 document import + ingestion-status endpoints.

These routes only translate HTTP ↔ services/repositories; all SQL,
hashing, parsing, and state logic lives in ``storage/``/``ingestion/``.
Counts reported here are *measured* from SQLite (parents/chunks
actually persisted) — there are no progress percentages. A document
in ``awaiting_indexing`` is reported as exactly that, never as ready.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ragbot.documents import DocumentOrigin
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.jobs import IngestionJobRepository
from ragbot.storage.records import DocumentRecord, IngestionJobRecord
from ragbot.storage.states import DocumentStatus

__all__ = ["router"]

router = APIRouter(tags=["documents"])


class DocumentResponse(BaseModel):
    id: str
    collection_id: str
    original_filename: str
    content_hash: str
    storage_path: str | None
    origin: str
    status: str
    parser_version: str | None
    chunker_version: str | None
    embedding_model: str | None
    index_version: str | None
    page_count: int | None
    error_message: str | None
    created_at: str
    updated_at: str
    parent_count: int
    chunk_count: int

    @classmethod
    def from_record(
        cls, record: DocumentRecord, counts: tuple[int, int]
    ) -> DocumentResponse:
        parent_count, chunk_count = counts
        return cls(
            id=record.id,
            collection_id=record.collection_id,
            original_filename=record.original_filename,
            content_hash=record.content_hash,
            storage_path=record.storage_path,
            origin=record.origin.value,
            status=record.status.value,
            parser_version=record.parser_version,
            chunker_version=record.chunker_version,
            embedding_model=record.embedding_model,
            index_version=record.index_version,
            page_count=record.page_count,
            error_message=record.error_message,
            created_at=record.created_at,
            updated_at=record.updated_at,
            parent_count=parent_count,
            chunk_count=chunk_count,
        )


class JobResponse(BaseModel):
    id: str
    document_id: str | None
    kind: str
    status: str
    attempts: int
    error_message: str | None
    started_at: str | None
    finished_at: str | None
    created_at: str
    updated_at: str
    parent_count: int | None
    chunk_count: int | None

    @classmethod
    def from_record(
        cls,
        record: IngestionJobRecord,
        counts: tuple[int, int] | None = None,
    ) -> JobResponse:
        parent_count, chunk_count = counts if counts is not None else (None, None)
        return cls(
            id=record.id,
            document_id=record.document_id,
            kind=record.kind,
            status=record.status.value,
            attempts=record.attempts,
            error_message=record.error_message,
            started_at=record.started_at,
            finished_at=record.finished_at,
            created_at=record.created_at,
            updated_at=record.updated_at,
            parent_count=parent_count,
            chunk_count=chunk_count,
        )


class ImportResponse(BaseModel):
    document: DocumentResponse
    job: JobResponse | None
    created: bool


def _database(request: Request) -> Database:
    database: Any = getattr(request.app.state, "database", None)
    if database is None:
        raise HTTPException(
            status_code=503,
            detail="database is not initialized (lifespan has not run)",
        )
    return database  # type: ignore[return-value]


def _document_or_404(documents: DocumentRepository, document_id: str) -> DocumentRecord:
    record = documents.get_document(document_id)
    if record is None:
        raise HTTPException(
            status_code=404, detail=f"document {document_id!r} not found"
        )
    return record


@router.post("/api/v1/documents/import")
def import_document(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008 - FastAPI dependency marker
    origin: str = Form("uploaded"),
    collection_id: str = Form("default"),
) -> JSONResponse:
    database = _database(request)
    settings = request.app.state.settings
    service = DocumentImportService(
        database, ContentAddressedFileStore(settings.resolved_files_dir)
    )
    try:
        origin_value = DocumentOrigin(origin)
        result = service.import_stream(
            file.file,
            original_filename=file.filename or "",
            origin=origin_value,
            collection_id=collection_id or "default",
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    documents = DocumentRepository(database)
    body = ImportResponse(
        document=DocumentResponse.from_record(
            result.document, documents.content_counts(result.document.id)
        ),
        job=(
            JobResponse.from_record(
                result.job, documents.content_counts(result.document.id)
            )
            if result.job is not None
            else None
        ),
        created=result.created,
    )
    return JSONResponse(
        status_code=201 if result.created else 200, content=body.model_dump()
    )


@router.get("/api/v1/documents", response_model=list[DocumentResponse])
def list_documents(
    request: Request,
    collection_id: str | None = None,
    status: DocumentStatus | None = None,
    limit: int = Query(100, ge=1, le=1000),
) -> list[DocumentResponse]:
    documents = DocumentRepository(_database(request))
    records = documents.list_documents(
        collection_id=collection_id, status=status, limit=limit
    )
    return [
        DocumentResponse.from_record(record, documents.content_counts(record.id))
        for record in records
    ]


@router.get("/api/v1/documents/{document_id}", response_model=DocumentResponse)
def get_document(request: Request, document_id: str) -> DocumentResponse:
    documents = DocumentRepository(_database(request))
    record = _document_or_404(documents, document_id)
    return DocumentResponse.from_record(record, documents.content_counts(record.id))


@router.get("/api/v1/documents/{document_id}/jobs", response_model=list[JobResponse])
def list_document_jobs(request: Request, document_id: str) -> list[JobResponse]:
    database = _database(request)
    documents = DocumentRepository(database)
    _document_or_404(documents, document_id)
    jobs = IngestionJobRepository(database)
    counts = documents.content_counts(document_id)
    return [
        JobResponse.from_record(record, counts)
        for record in jobs.list_jobs(document_id=document_id)
    ]


@router.get("/api/v1/ingestion-jobs/{job_id}", response_model=JobResponse)
def get_job(request: Request, job_id: str) -> JobResponse:
    database = _database(request)
    jobs = IngestionJobRepository(database)
    record = jobs.get_job(job_id)
    if record is None:
        raise HTTPException(
            status_code=404, detail=f"ingestion job {job_id!r} not found"
        )
    counts = (
        DocumentRepository(database).content_counts(record.document_id)
        if record.document_id is not None
        else None
    )
    return JobResponse.from_record(record, counts)

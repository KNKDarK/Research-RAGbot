"""Repository transaction/constraint/state tests (temporary databases)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ragbot.documents import Chunk, DocumentOrigin, ParentSection
from ragbot.storage.catalog import IndexManifestRepository, SettingsRepository
from ragbot.storage.chats import ChatRepository
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.jobs import IngestionJobRepository
from ragbot.storage.records import DocumentRecord, IndexManifestStatus
from ragbot.storage.states import (
    DocumentStatus,
    IngestionJobStatus,
    InvalidStateTransition,
)

HASH_A = "aa" * 32
HASH_B = "bb" * 32
HASH_C = "cc" * 32


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    db = Database(tmp_path / "ragbot.sqlite3")
    db.initialize()
    return db


@pytest.fixture()
def documents(database: Database) -> DocumentRepository:
    return DocumentRepository(database)


def _chunk(
    *,
    chunk_id: str = "chunk-1",
    document_id: str = "doc-1",
    parent_id: str = "parent-1",
    content_hash: str = HASH_A,
    text: str = "chunk text",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        parent_id=parent_id,
        collection_id="col-1",
        text=text,
        original_filename="paper.pdf",
        content_hash=content_hash,
        parser_version="parser-test-1",
        embedding_model="bge-m3",
        index_version="idx-1",
        origin=DocumentOrigin.UPLOADED,
        page_start=2,
        page_end=2,
    )


def _parent(document_id: str = "doc-1") -> ParentSection:
    return ParentSection(
        parent_id="parent-1",
        document_id=document_id,
        text="parent section text",
        page_start=1,
        page_end=3,
        section_title="Intro",
    )


def _create_doc(repo: DocumentRepository, **overrides: object) -> DocumentRecord:
    kwargs: dict[str, object] = {
        "document_id": "doc-1",
        "collection_id": "col-1",
        "original_filename": "paper.pdf",
        "content_hash": HASH_A,
        "origin": DocumentOrigin.UPLOADED,
    }
    kwargs.update(overrides)
    return repo.create_document(**kwargs)  # type: ignore[arg-type]


# -- documents ---------------------------------------------------------------


def test_new_document_starts_queued_never_ready(
    documents: DocumentRepository,
) -> None:
    record = _create_doc(documents)
    assert record.status is DocumentStatus.QUEUED
    assert record.error_message is None
    assert record.created_at == record.updated_at
    assert documents.get_document("doc-1") == record
    assert documents.get_document("missing") is None


def test_document_content_hash_uniqueness_and_validation(
    documents: DocumentRepository,
) -> None:
    _create_doc(documents)
    with pytest.raises(sqlite3.IntegrityError):
        _create_doc(documents, document_id="doc-2")  # same content_hash
    with pytest.raises(ValueError, match="content_hash"):
        _create_doc(documents, document_id="doc-3", content_hash="nope")
    with pytest.raises(ValueError, match="original_filename"):
        _create_doc(
            documents,
            document_id="doc-4",
            content_hash=HASH_B,
            original_filename="../paper.pdf",
        )


def test_document_transition_walks_pipeline_to_ready(
    documents: DocumentRepository,
) -> None:
    _create_doc(documents)
    for target in (
        DocumentStatus.PARSING,
        DocumentStatus.CHUNKING,
        DocumentStatus.AWAITING_INDEXING,
        DocumentStatus.EMBEDDING,
        DocumentStatus.INDEXING,
        DocumentStatus.READY,
    ):
        record = documents.transition_status("doc-1", target)
        assert record.status is target


def test_document_cannot_skip_to_ready_or_fail_without_reason(
    documents: DocumentRepository,
) -> None:
    _create_doc(documents)
    with pytest.raises(InvalidStateTransition):
        documents.transition_status("doc-1", DocumentStatus.READY)
    with pytest.raises(ValueError, match="error_message"):
        documents.transition_status("doc-1", DocumentStatus.FAILED)
    doc = documents.get_document("doc-1")
    assert doc is not None and doc.status is DocumentStatus.QUEUED


def test_document_failure_records_error_and_retry_clears_it(
    documents: DocumentRepository,
) -> None:
    _create_doc(documents)
    documents.transition_status("doc-1", DocumentStatus.PARSING)
    failed = documents.transition_status(
        "doc-1", DocumentStatus.FAILED, error_message="parse exploded"
    )
    assert failed.error_message == "parse exploded"
    retried = documents.transition_status("doc-1", DocumentStatus.QUEUED)
    assert retried.status is DocumentStatus.QUEUED
    assert retried.error_message is None
    with pytest.raises(LookupError):
        documents.transition_status("missing", DocumentStatus.PARSING)


def test_list_documents_filters(documents: DocumentRepository) -> None:
    _create_doc(documents)
    _create_doc(
        documents,
        document_id="doc-2",
        content_hash=HASH_B,
        collection_id="col-2",
        origin=DocumentOrigin.PRELOADED,
    )
    assert len(documents.list_documents(collection_id="col-1")) == 1
    assert len(documents.list_documents(status=DocumentStatus.QUEUED)) == 2
    assert documents.list_documents(status=DocumentStatus.READY) == []


def test_paper_metadata_roundtrip_fk_and_doi_uniqueness(
    documents: DocumentRepository,
) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        documents.set_paper_metadata("missing-doc", title="x")
    _create_doc(documents)
    _create_doc(documents, document_id="doc-2", content_hash=HASH_B)
    record = documents.set_paper_metadata(
        "doc-1",
        title="A Paper",
        authors=("Ada", "Alan"),
        year=2024,
        doi="10.0000/test",
        metadata={"source": "fixture"},
    )
    assert record.authors == ("Ada", "Alan")
    assert record.metadata == {"source": "fixture"}
    assert documents.get_paper_metadata("doc-1") == record
    with pytest.raises(sqlite3.IntegrityError):
        documents.set_paper_metadata("doc-2", doi="10.0000/test")


# -- parents / chunks / bundles ------------------------------------------------


def test_parent_and_chunk_foreign_keys_and_ordinals(
    documents: DocumentRepository,
) -> None:
    _create_doc(documents)
    parent = documents.create_parent_section(_parent(), ordinal=0)
    assert parent.section_title == "Intro"
    with pytest.raises(sqlite3.IntegrityError):
        documents.create_parent_section(_parent(), ordinal=0)  # duplicate id/ordinal

    chunk = documents.create_chunk(_chunk(), ordinal=0, chunker_version="chunker-1")
    assert chunk.parent_id == "parent-1"
    assert chunk.parser_version == "parser-test-1"
    with pytest.raises(sqlite3.IntegrityError):
        documents.create_chunk(
            _chunk(chunk_id="chunk-2"), ordinal=0, chunker_version="chunker-1"
        )
    with pytest.raises(sqlite3.IntegrityError):
        documents.create_chunk(
            _chunk(chunk_id="chunk-3", parent_id="missing-parent"),
            ordinal=1,
            chunker_version="chunker-1",
        )


def test_bundle_inserts_atomically(documents: DocumentRepository) -> None:
    record = documents.create_document_with_content(
        document_id="doc-1",
        collection_id="col-1",
        original_filename="paper.pdf",
        content_hash=HASH_A,
        origin=DocumentOrigin.UPLOADED,
        parents=[_parent()],
        chunks=[_chunk()],
        chunker_version="chunker-1",
        parser_version="parser-test-1",
    )
    assert record.status is DocumentStatus.QUEUED
    assert documents.get_paper_metadata("doc-1") is None


def test_bundle_rolls_back_everything_on_fk_failure(
    documents: DocumentRepository,
) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        documents.create_document_with_content(
            document_id="doc-1",
            collection_id="col-1",
            original_filename="paper.pdf",
            content_hash=HASH_A,
            origin=DocumentOrigin.UPLOADED,
            parents=[_parent()],
            chunks=[_chunk(parent_id="missing-parent")],
            chunker_version="chunker-1",
        )
    # Nothing from the failed bundle survived — not even the document row.
    assert documents.get_document("doc-1") is None
    assert documents.list_documents() == []


def test_bundle_rejects_chunk_disagreeing_with_document(
    documents: DocumentRepository,
) -> None:
    with pytest.raises(ValueError, match="content_hash disagrees"):
        documents.create_document_with_content(
            document_id="doc-1",
            collection_id="col-1",
            original_filename="paper.pdf",
            content_hash=HASH_A,
            origin=DocumentOrigin.UPLOADED,
            chunks=[_chunk(content_hash=HASH_B)],
            chunker_version="chunker-1",
        )
    assert documents.get_document("doc-1") is None


def test_explicit_transaction_rolls_back_on_error(database: Database) -> None:
    with (
        database.connection() as conn,
        pytest.raises(RuntimeError, match="boom"),
        database.transaction(conn),
    ):
        conn.execute("INSERT INTO settings (key, value_json) VALUES ('k', '1')")
        raise RuntimeError("boom")
    with database.connection() as conn:
        row = conn.execute("SELECT * FROM settings WHERE key = 'k'").fetchone()
    assert row is None


# -- jobs ------------------------------------------------------------------------


def test_job_lifecycle_timestamps_attempts_and_retry(
    database: Database, documents: DocumentRepository
) -> None:
    _create_doc(documents)
    jobs = IngestionJobRepository(database)
    job = jobs.create_job(job_id="job-1", kind="ingest", document_id="doc-1")
    assert job.status is IngestionJobStatus.QUEUED
    assert job.attempts == 0
    assert job.started_at is None and job.finished_at is None

    started = jobs.transition_job("job-1", IngestionJobStatus.PARSING)
    assert started.started_at is not None
    with pytest.raises(ValueError, match="error_message"):
        jobs.transition_job("job-1", IngestionJobStatus.FAILED)
    failed = jobs.transition_job(
        "job-1", IngestionJobStatus.FAILED, error_message="disk gone"
    )
    assert failed.error_message == "disk gone"
    assert failed.finished_at is not None

    retried = jobs.transition_job("job-1", IngestionJobStatus.QUEUED)
    assert retried.attempts == 1
    assert retried.started_at is None and retried.finished_at is None
    assert retried.error_message is None


def test_job_succeeded_is_terminal_and_unique_active_per_document(
    database: Database, documents: DocumentRepository
) -> None:
    _create_doc(documents)
    jobs = IngestionJobRepository(database)
    jobs.create_job(job_id="job-1", kind="ingest", document_id="doc-1")
    with pytest.raises(sqlite3.IntegrityError):
        jobs.create_job(job_id="job-2", kind="ingest", document_id="doc-1")
    for target in (
        IngestionJobStatus.PARSING,
        IngestionJobStatus.CHUNKING,
        IngestionJobStatus.AWAITING_INDEXING,
        IngestionJobStatus.EMBEDDING,
        IngestionJobStatus.INDEXING,
        IngestionJobStatus.SUCCEEDED,
    ):
        jobs.transition_job("job-1", target)
    with pytest.raises(InvalidStateTransition):
        jobs.transition_job("job-1", IngestionJobStatus.QUEUED)
    # A finished job frees the document for a new (reindex) job.
    jobs.create_job(job_id="job-3", kind="reindex", document_id="doc-1")
    with pytest.raises(ValueError, match="kind"):
        jobs.create_job(job_id="job-4", kind="teleport")


# -- chats -----------------------------------------------------------------------


def test_chat_messages_are_ordered_and_citations_link_chunks(
    database: Database, documents: DocumentRepository
) -> None:
    documents.create_document_with_content(
        document_id="doc-1",
        collection_id="col-1",
        original_filename="paper.pdf",
        content_hash=HASH_A,
        origin=DocumentOrigin.UPLOADED,
        parents=[_parent()],
        chunks=[_chunk()],
        chunker_version="chunker-1",
    )
    chats = ChatRepository(database)
    chats.create_chat(chat_id="chat-1", title="Questions")
    first = chats.add_message(
        message_id="m1", chat_id="chat-1", role="user", content="What dataset?"
    )
    second = chats.add_message(
        message_id="m2",
        chat_id="chat-1",
        role="assistant",
        content="It used X.",
        model="fixture-model",
    )
    assert (first.ordinal, second.ordinal) == (0, 1)
    assert [m.id for m in chats.list_messages("chat-1")] == ["m1", "m2"]

    citation = chats.add_citation(
        message_id="m2",
        chunk_id="chunk-1",
        evidence_id="E1",
        page_start=2,
        page_end=2,
    )
    assert citation.evidence_id == "E1"
    with pytest.raises(sqlite3.IntegrityError):
        chats.add_citation(message_id="m2", chunk_id="chunk-1", evidence_id="E1")
    with pytest.raises(sqlite3.IntegrityError):
        chats.add_citation(message_id="m2", chunk_id="missing", evidence_id="E2")
    with pytest.raises(ValueError, match="role"):
        chats.add_message(
            message_id="m3", chat_id="chat-1", role="pirate", content="arr"
        )
    with pytest.raises(sqlite3.IntegrityError):
        chats.add_message(
            message_id="m4", chat_id="missing-chat", role="user", content="hi"
        )


# -- manifests & settings ----------------------------------------------------------


def test_index_manifest_activation_retires_previous(
    database: Database,
) -> None:
    manifests = IndexManifestRepository(database)
    manifests.create_manifest(
        manifest_id="mf-1",
        index_version="idx-1",
        embedding_model="bge-m3",
        collection_name="chunks_idx_1",
        vector_dimension=1024,
    )
    manifests.create_manifest(
        manifest_id="mf-2",
        index_version="idx-2",
        embedding_model="bge-m3",
        collection_name="chunks_idx_2",
    )
    first = manifests.activate_manifest("mf-1")
    assert first.status is IndexManifestStatus.ACTIVE
    assert first.activated_at is not None
    second = manifests.activate_manifest("mf-2")
    assert second.status is IndexManifestStatus.ACTIVE
    retired = manifests.get_manifest("mf-1")
    assert retired is not None and retired.status is IndexManifestStatus.RETIRED
    assert retired.retired_at is not None
    active = manifests.get_active()
    assert active is not None and active.id == "mf-2"
    with pytest.raises(sqlite3.IntegrityError):
        manifests.create_manifest(
            manifest_id="mf-3",
            index_version="idx-3",
            embedding_model="bge-m3",
            collection_name="chunks_idx_3",
            status=IndexManifestStatus.ACTIVE,
        )


def test_failed_manifest_cannot_be_activated(database: Database) -> None:
    manifests = IndexManifestRepository(database)
    manifests.create_manifest(
        manifest_id="mf-1",
        index_version="idx-1",
        embedding_model="bge-m3",
        collection_name="chunks_idx_1",
    )
    failed = manifests.mark_failed("mf-1", "dimension mismatch")
    assert failed.status is IndexManifestStatus.FAILED
    assert failed.error_message == "dimension mismatch"
    with pytest.raises(ValueError, match="failed manifest"):
        manifests.activate_manifest("mf-1")


def test_settings_repository_json_roundtrip(database: Database) -> None:
    settings = SettingsRepository(database)
    assert settings.get("missing", "fallback") == "fallback"
    settings.set("name", "ragbot")
    settings.set("retries", 3)
    settings.set("flags", {"a": [1, True, None]})
    assert settings.get("name") == "ragbot"
    assert settings.get("retries") == 3
    assert settings.get("flags") == {"a": [1, True, None]}
    settings.set("retries", 4)  # overwrite
    assert settings.get("retries") == 4
    assert settings.get_all()["name"] == "ragbot"
    assert settings.delete("retries") is True
    assert settings.delete("retries") is False
    with pytest.raises(TypeError):
        settings.set("bad", object())

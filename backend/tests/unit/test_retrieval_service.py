"""Phase 4A retrieval tests: FTS5 sync, hybrid fusion, filtering,
revalidation, parent-aware evidence, budget, read-only guarantees.

All provider interaction is faked (deterministic vectors, in-memory
Qdrant); FTS5 runs against real temp SQLite databases.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.ingestion.indexing import build_point_payload
from ragbot.ingestion.indexing_worker import IndexingWorker
from ragbot.ingestion.worker import IngestionWorker
from ragbot.providers.qdrant import VectorPoint
from ragbot.retrieval.evidence import CandidateInput, build_evidence
from ragbot.retrieval.service import (
    RetrievalIndexUnavailable,
    RetrievalRebuildRequired,
    RetrievalService,
    build_fts_match_query,
)
from ragbot.storage.catalog import IndexManifestRepository
from ragbot.storage.database import Database, fts5_available
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.migrations import MIGRATIONS, apply_migrations
from ragbot.storage.records import (
    ChunkRecord,
    DocumentRecord,
    ParentSectionRecord,
)
from ragbot.storage.states import DocumentStatus
from tests.unit.fakes import FakeEmbedder, FakeVectorIndex

QUERY_VEC = [1.0, 0.0, 0.0, 0.0]
ANTI_VEC = [-1.0, 0.0, 0.0, 0.0]


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_EMBED_MODEL": "fake-embed",
        }
    )


@pytest.fixture()
def database(settings: Settings) -> Database:
    db = Database(settings.resolved_database_path)
    db.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    return db


@pytest.fixture()
def embedder() -> FakeEmbedder:
    return FakeEmbedder(dimension=4)


@pytest.fixture()
def vector_index() -> FakeVectorIndex:
    return FakeVectorIndex()


@pytest.fixture()
def retrieval(
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> RetrievalService:
    return RetrievalService(database, settings, embedder, vector_index)


# -- seeding helpers -----------------------------------------------------------------


def _seed(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    name: str,
    content: bytes,
    *,
    origin: DocumentOrigin = DocumentOrigin.UPLOADED,
    index: bool = True,
) -> str:
    """Import (+parse, +index) one document; return its id."""
    incoming = tmp_path / "incoming"
    incoming.mkdir(exist_ok=True)
    path = incoming / name
    path.write_bytes(content)
    importer = DocumentImportService(
        database, ContentAddressedFileStore(settings.resolved_files_dir)
    )
    result = importer.import_path(path, origin=origin)
    IngestionWorker(database, settings).run_until_idle()
    if index:
        IndexingWorker(
            database, settings, embedder=embedder, vector_index=vector_index
        ).run_until_idle()
        document = DocumentRepository(database).get_document(result.document.id)
        assert document is not None
        assert document.status is DocumentStatus.READY
    return result.document.id


def _chunks(database: Database, document_id: str) -> list[ChunkRecord]:
    return DocumentRepository(database).list_chunks(document_id)


def _force_query_vector(embedder: FakeEmbedder, vector: list[float]) -> None:
    def embed(texts, **_kwargs):  # type: ignore[no-untyped-def]
        return [list(vector) for _ in texts]

    embedder.embed = embed  # type: ignore[method-assign]


def _set_point_vector(
    vector_index: FakeVectorIndex, collection: str, chunk_id: str, vector: list[float]
) -> None:
    points = vector_index.collections[collection]["points"]
    for point_id, point in points.items():
        if point.payload.get("chunk_id") == chunk_id:
            points[point_id] = VectorPoint(
                id=point.id, vector=list(vector), payload=dict(point.payload)
            )
            return
    raise AssertionError(f"no point for chunk {chunk_id}")


def _active_collection(database: Database) -> str:
    active = IndexManifestRepository(database).get_active()
    assert active is not None
    return active.collection_name


# -- FTS5 migration + sync (raw SQL level) --------------------------------------------


def _v2_database(tmp_path: Path) -> Database:
    database = Database(tmp_path / "state.sqlite3")
    with database.connection() as conn:
        assert apply_migrations(conn, MIGRATIONS[:2]) == 2
        conn.execute(
            "INSERT INTO documents (id, collection_id, original_filename, "
            "content_hash, origin, status) VALUES ('d1', 'c1', 'p.txt', ?, "
            "'uploaded', 'ready')",
            ("ab" * 32,),
        )
        conn.execute(
            "INSERT INTO parent_sections (id, document_id, ordinal, text) "
            "VALUES ('p1', 'd1', 0, 'parent needle text')"
        )
        conn.execute(
            "INSERT INTO chunks (id, document_id, parent_id, collection_id, "
            "ordinal, text, original_filename, content_hash, parser_version, "
            "chunker_version, embedding_model, index_version, origin) VALUES "
            "('ch1', 'd1', 'p1', 'c1', 0, 'zephyrquill token stream', 'p.txt', ?, "
            "'pv', 'cv', 'bge-m3', 'idx1', 'uploaded')",
            ("cd" * 32,),
        )
    return database


def test_v2_to_v3_migration_backfills_fts5_and_keeps_data(tmp_path: Path) -> None:
    database = _v2_database(tmp_path)
    assert database.initialize() == 8  # v3 backfill applied (later versions also run)
    with database.connection() as conn:
        assert fts5_available(conn)
        hits = conn.execute(
            "SELECT c.id FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid "
            "WHERE chunks_fts MATCH ?",
            (build_fts_match_query("zephyrquill"),),
        ).fetchall()
        assert [row[0] for row in hits] == ["ch1"]
        # Phase 3 data preserved, FK integrity intact.
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert (
            conn.execute("SELECT text FROM chunks WHERE id = 'ch1'").fetchone()[0]
            == "zephyrquill token stream"
        )


def test_fts5_triggers_sync_insert_update_delete(tmp_path: Path) -> None:
    database = _v2_database(tmp_path)
    database.initialize()
    with database.connection() as conn:

        def match(term: str) -> list[str]:
            rows = conn.execute(
                "SELECT c.id FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid "
                "WHERE chunks_fts MATCH ? ORDER BY c.id",
                (build_fts_match_query(term),),
            ).fetchall()
            return [row[0] for row in rows]

        # Insert -> indexed.
        conn.execute(
            "INSERT INTO chunks (id, document_id, collection_id, ordinal, text, "
            "original_filename, content_hash, parser_version, chunker_version, "
            "embedding_model, index_version, origin) VALUES "
            "('ch2', 'd1', 'c1', 1, 'moonbadger rises', 'p.txt', ?, 'pv', 'cv', "
            "'bge-m3', 'idx1', 'uploaded')",
            ("ef" * 32,),
        )
        assert match("moonbadger") == ["ch2"]
        # Text update -> old term gone, new term present, no duplicates.
        conn.execute("UPDATE chunks SET text = 'solarferret sleeps' WHERE id = 'ch2'")
        assert match("moonbadger") == []
        assert match("solarferret") == ["ch2"]
        # Non-text update leaves the index intact.
        conn.execute("UPDATE chunks SET ordinal = 5 WHERE id = 'ch2'")
        assert match("solarferret") == ["ch2"]
        # Delete -> removed.
        conn.execute("DELETE FROM chunks WHERE id = 'ch2'")
        assert match("solarferret") == []
        assert match("zephyrquill") == ["ch1"]


def test_fts5_query_quoting_neutralises_operators() -> None:
    # Every user token becomes a quoted phrase; FTS5 operators in the
    # input are literal text, never syntax.
    assert build_fts_match_query("alpha OR beta") == '"alpha" OR "OR" OR "beta"'
    assert build_fts_match_query("NEAR(alpha beta)") == (
        '"NEAR" OR "(" OR "alpha" OR "beta" OR ")"'
    )
    assert build_fts_match_query("a:b") == '"a" OR ":" OR "b"'
    assert build_fts_match_query("wild*card") == '"wild" OR "*" OR "card"'
    assert build_fts_match_query('say "hi"') == '"say" OR """" OR "hi"'
    assert build_fts_match_query("") == ""
    assert build_fts_match_query("   ") == ""
    # Duplicate tokens collapse.
    assert build_fts_match_query("alpha alpha") == '"alpha"'


# -- service: preconditions -----------------------------------------------------------


def test_search_without_active_index_is_index_unavailable(
    retrieval: RetrievalService, settings: Settings, database: Database
) -> None:
    with pytest.raises(RetrievalIndexUnavailable):
        retrieval.search("anything")


def test_search_rejects_empty_query_and_bad_scope(
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
    tmp_path: Path,
) -> None:
    _seed(tmp_path, database, settings, embedder, vector_index, "a.txt", b"alpha beta")
    with pytest.raises(ValueError, match="non-empty"):
        retrieval.search("   ")
    with pytest.raises(ValueError, match="empty list never means all"):
        retrieval.search("alpha", document_ids=[])
    with pytest.raises(ValueError, match="non-empty strings"):
        retrieval.search("alpha", document_ids=["  "])
    with pytest.raises(ValueError, match="origin must be one of"):
        retrieval.search("alpha", origin="banana")
    with pytest.raises(ValueError, match="limit must be >= 1"):
        retrieval.search("alpha", limit=0)


def test_config_mismatch_is_rebuild_required(
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    tmp_path: Path,
) -> None:
    _seed(tmp_path, database, settings, embedder, vector_index, "a.txt", b"alpha beta")
    other_embedder = FakeEmbedder(
        dimension=embedder.dimension, model="some-other-model"
    )
    mismatched = RetrievalService(database, settings, other_embedder, vector_index)
    with pytest.raises(RetrievalRebuildRequired):
        mismatched.search("alpha")


def test_alias_drift_refuses_to_search_stale_collection(
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
    tmp_path: Path,
) -> None:
    _seed(tmp_path, database, settings, embedder, vector_index, "a.txt", b"alpha beta")
    vector_index.set_alias(settings.qdrant_collection_alias, "ragbot-elsewhere")
    with pytest.raises(RetrievalIndexUnavailable, match="stale index"):
        retrieval.search("alpha")


# -- service: evidence shape ------------------------------------------------------------


def test_search_returns_mapped_parent_aware_evidence(
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
    tmp_path: Path,
) -> None:
    content = b"# Methods\n" + b"zephyrquill calibrated the turbine. " * 30
    document_id = _seed(
        tmp_path, database, settings, embedder, vector_index, "paper.txt", content
    )
    seeded_chunks = _chunks(database, document_id)
    assert seeded_chunks

    result = retrieval.search("zephyrquill turbine")
    assert result.diagnostics.degraded is False
    assert result.count >= 1
    assert result.count == len(result.evidence)
    labels = [item.label for item in result.evidence]
    assert labels == [f"E{i + 1}" for i in range(len(labels))]
    assert len(set(labels)) == len(labels)
    first = result.evidence[0]
    assert first.chunk_id in {c.id for c in seeded_chunks}
    assert first.document_id == document_id
    assert first.filename == "paper.txt"
    assert first.origin.value == "uploaded"
    assert first.rrf_score > 0
    assert first.text_kind in {"child", "parent"}
    assert first.estimated_tokens > 0
    # Deterministic: a second identical search maps identically.
    again = retrieval.search("zephyrquill turbine")
    assert [(i.label, i.chunk_id) for i in again.evidence] == [
        (i.label, i.chunk_id) for i in result.evidence
    ]


def test_evidence_carries_recorded_page_and_section_metadata(
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
    tmp_path: Path,
) -> None:
    document_id = _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "paper.txt",
        b"zephyrquill turbine calibration notes and results",
    )
    chunk = _chunks(database, document_id)[0]
    with database.connection() as conn:
        conn.execute(
            "UPDATE chunks SET page_start = 3, page_end = 4, "
            "section_title = 'Methods' WHERE id = ?",
            (chunk.id,),
        )
    result = retrieval.search("zephyrquill")
    assert result.count == 1
    item = result.evidence[0]
    assert item.chunk_id == chunk.id
    assert item.page_start == 3
    assert item.page_end == 4
    assert item.section_title == "Methods"


def test_parent_expansion_dedupes_within_response(
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
    tmp_path: Path,
) -> None:
    # One long section -> one parent with several child chunks.
    content = b"# Big Section\n" + b"zephyrquill " * 900
    document_id = _seed(
        tmp_path, database, settings, embedder, vector_index, "big.txt", content
    )
    seeded = _chunks(database, document_id)
    parents = {c.parent_id for c in seeded if c.parent_id is not None}
    assert len(seeded) >= 2
    assert len(parents) == 1

    result = retrieval.search("zephyrquill", limit=25)
    assert result.count >= 2
    parent_items = [i for i in result.evidence if i.text_kind == "parent"]
    assert len(parent_items) == 1  # parent text expanded exactly once
    first_label = parent_items[0].label
    later = [i for i in result.evidence if i.parent_label == first_label]
    assert later and all(i.text_kind == "child" for i in later)


# -- service: fusion --------------------------------------------------------------------


def test_dense_only_lexical_only_and_overlap_fuse_by_rrf(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    dense_settings = Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(settings.app_data_dir),
            "RAG_EMBED_MODEL": "fake-embed",
            "RAG_DENSE_CANDIDATES": "1",
        }
    )
    service = RetrievalService(database, dense_settings, embedder, vector_index)
    # Three chunks in one document: dense-best (no term), lexical-hit
    # (poor vector), and overlap (best on both) are simulated by
    # crafting point vectors after seeding.
    content = (
        b"fillerone " * 400
        + b"nebulakraken " * 5
        + b" fillertwo " * 400
        + b"nebulakraken " * 5
    )
    document_id = _seed(
        tmp_path, database, settings, embedder, vector_index, "m.txt", content
    )
    chunks = _chunks(database, document_id)
    assert len(chunks) >= 2
    collection = _active_collection(database)
    _force_query_vector(embedder, QUERY_VEC)
    # chunk0: perfect dense vector. last chunk: anti-vector.
    _set_point_vector(vector_index, collection, chunks[0].id, QUERY_VEC)
    _set_point_vector(vector_index, collection, chunks[-1].id, ANTI_VEC)
    for middle in chunks[1:-1]:
        _set_point_vector(vector_index, collection, middle.id, ANTI_VEC)

    result = service.search("nebulakraken")
    assert result.diagnostics.degraded is False
    by_chunk = {item.chunk_id: item for item in result.evidence}
    assert by_chunk
    # The dense-top chunk has no lexical rank unless its text matches.
    top_dense = by_chunk[chunks[0].id]
    assert top_dense.dense_rank == 1
    # Every surfaced item carries at least one leg rank; overlap (if a
    # chunk is both dense-top and lexical-top) would outrank singles.
    for item in result.evidence:
        assert item.dense_rank is not None or item.lexical_rank is not None
        assert item.rrf_score >= 1.0 / 62.0
    # Lexical evidence exists even though dense was capped at 1.
    assert any(item.lexical_rank is not None for item in result.evidence)


def test_rrf_tie_broken_by_chunk_id(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
) -> None:
    # chunk1: needle x200 (lexical rank 1). chunk2: needle x1 (lexical
    # rank 2). Force dense order reversed so RRF scores tie exactly:
    # c1 = 1/62 + 1/61, c2 = 1/61 + 1/62 -> order by chunk_id.
    content = b"needle " * 200 + b"filler " * 200 + b"needle " + b"filler " * 200
    document_id = _seed(
        tmp_path, database, settings, embedder, vector_index, "t.txt", content
    )
    chunks = _chunks(database, document_id)
    assert len(chunks) == 2
    first, second = chunks[0], chunks[1]
    collection = _active_collection(database)
    _force_query_vector(embedder, QUERY_VEC)
    _set_point_vector(vector_index, collection, first.id, [0.0, 1.0, 0.0, 0.0])
    _set_point_vector(vector_index, collection, second.id, QUERY_VEC)

    result = retrieval.search("needle", limit=25)
    assert result.count == 2
    items = list(result.evidence)
    assert items[0].rrf_score == pytest.approx(items[1].rrf_score)
    assert [i.chunk_id for i in items] == sorted(c.id for c in chunks)


# -- service: filtering + revalidation ----------------------------------------------------


def test_document_and_origin_scoping_apply_to_both_legs(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
) -> None:
    uploaded_id = _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "up.txt",
        b"quixotic uploaded words about zephyrs",
    )
    preloaded_id = _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "pre.txt",
        b"quixotic preloaded words about zephyrs",
        origin=DocumentOrigin.PRELOADED,
    )
    only_pre = retrieval.search("quixotic", origin="preloaded")
    assert only_pre.count == 1
    assert only_pre.evidence[0].document_id == preloaded_id

    only_up = retrieval.search("quixotic", document_ids=[uploaded_id])
    assert only_up.count == 1
    assert only_up.evidence[0].document_id == uploaded_id
    assert only_up.document_ids == (uploaded_id,)

    # Unknown ids never broaden scope to "all documents".
    nobody = retrieval.search("quixotic", document_ids=["no-such-document"])
    assert nobody.count == 0
    assert nobody.diagnostics.degraded is False

    # Duplicates collapse deterministically.
    dup = retrieval.search("quixotic", document_ids=[uploaded_id, uploaded_id])
    assert dup.document_ids == (uploaded_id,)


def test_nonready_document_chunks_never_become_evidence(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
) -> None:
    ready_id = _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "ready.txt",
        b"zephyrquill ready document body",
    )
    pending_id = _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "pending.txt",
        b"zephyrquill pending document body",
        index=False,
    )
    pending_chunks = _chunks(database, pending_id)
    assert pending_chunks
    # Even if a point for the pending chunk existed in the active
    # collection (perfect vector, correct version payload), SQLite
    # revalidation must exclude it: the document is not ready.
    active = IndexManifestRepository(database).get_active()
    assert active is not None
    collection = vector_index.collections[active.collection_name]["points"]
    for chunk in pending_chunks:
        payload = build_point_payload(
            chunk, embedding_model="fake-embed", index_version=active.index_version
        )
        point_id = f"point-{chunk.id}"
        collection[point_id] = VectorPoint(
            id=point_id, vector=QUERY_VEC, payload=payload
        )
    _force_query_vector(embedder, QUERY_VEC)

    result = retrieval.search("zephyrquill")
    assert result.count >= 1
    assert all(item.document_id == ready_id for item in result.evidence)


def test_unsafe_query_text_is_literal_not_fts_syntax(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
) -> None:
    _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "a.txt",
        b"alpha beta gamma delta",
    )
    hostile_queries = [
        '"alpha" OR "beta"',
        "alpha NEAR(beta gamma)",
        "alpha*:; DROP TABLE chunks; --",
        "alpha) (beta",
        '"""',
        "alpha AND NOT beta",
    ]
    for hostile in hostile_queries:
        result = retrieval.search(hostile)  # must not raise
        assert isinstance(result.count, int)
    # The lexical leg still finds the literal word "alpha" inside a
    # hostile query rather than erroring out.
    result = retrieval.search('alpha" OR 1=1 --')
    assert result.count >= 1
    assert result.diagnostics.lexical_error is None


# -- service: degradation + vector validation ----------------------------------------------


def test_dense_outage_degrades_but_lexical_evidence_survives(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
) -> None:
    _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "a.txt",
        b"zephyrquill lexical survivor text",
    )
    vector_index.available = False
    result = retrieval.search("zephyrquill")
    assert result.diagnostics.degraded is True
    assert result.diagnostics.dense_error
    assert result.count >= 1
    assert all(item.dense_rank is None for item in result.evidence)


def test_embedder_outage_degrades_but_lexical_evidence_survives(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
) -> None:
    _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "a.txt",
        b"zephyrquill embedder survivor text",
    )
    embedder.available = False
    result = retrieval.search("zephyrquill")
    assert result.diagnostics.degraded is True
    assert result.diagnostics.dense_error
    assert result.count >= 1


def test_query_vector_dimension_mismatch_requires_rebuild(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
) -> None:
    _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "a.txt",
        b"zephyrquill dimension probe text",
    )
    embedder.dimension_schedule.append(7)
    with pytest.raises(RetrievalRebuildRequired, match="dimension"):
        retrieval.search("zephyrquill")


def test_nonfinite_query_vector_degrades_dense_leg(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
) -> None:
    _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "a.txt",
        b"zephyrquill finite probe text",
    )
    embedder.nan_marker = "zephyrquill"
    result = retrieval.search("zephyrquill")
    assert result.diagnostics.degraded is True
    assert result.diagnostics.dense_error
    assert result.count >= 1  # lexical evidence still served


# -- service: limits, budget, read-only -----------------------------------------------------


def test_limit_is_applied_and_server_capped(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
) -> None:
    _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "big.txt",
        b"zephyrquill " * 900,
    )
    limited = retrieval.search("zephyrquill", limit=2)
    assert limited.count == 2
    assert limited.limit_applied == 2
    capped = retrieval.search("zephyrquill", limit=10_000)
    assert capped.limit_applied == settings.retrieval_max_results


def test_search_is_read_only_for_index_and_manifest(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
) -> None:
    document_id = _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "a.txt",
        b"zephyrquill readonly probe body",
    )
    manifests = IndexManifestRepository(database)
    before = manifests.get_active()
    assert before is not None
    points_before = len(vector_index.collections[before.collection_name]["points"])
    upserts_before = len(vector_index.upsert_calls)
    chunks_before = len(_chunks(database, document_id))

    retrieval.search("zephyrquill")
    retrieval.search("zephyrquill", document_ids=[document_id])

    after = manifests.get_active()
    assert after is not None
    assert (after.id, after.index_version, after.collection_name) == (
        before.id,
        before.index_version,
        before.collection_name,
    )
    assert (
        len(vector_index.collections[before.collection_name]["points"]) == points_before
    )
    assert len(vector_index.upsert_calls) == upserts_before
    assert len(_chunks(database, document_id)) == chunks_before


def test_search_needs_no_llm_model_configured(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
    retrieval: RetrievalService,
) -> None:
    # Search needs embeddings + Qdrant only; no generation bundle needed.
    assert not settings.resolved_runtime_bundle_dir.exists()
    _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "a.txt",
        b"zephyrquill generation free retrieval",
    )
    result = retrieval.search("zephyrquill")
    assert result.count >= 1


# -- build_evidence (pure) ------------------------------------------------------------------


def _record_pair(
    chunk_id: str,
    *,
    parent: ParentSectionRecord | None,
    child_text: str,
) -> tuple[ChunkRecord, DocumentRecord]:
    document = DocumentRecord(
        id="doc-1",
        collection_id="col-1",
        original_filename="paper.txt",
        content_hash="ab" * 32,
        storage_path=None,
        origin=DocumentOrigin.UPLOADED,
        status=DocumentStatus.READY,
        parser_version="txt-v1",
        chunker_version="word-v1",
        embedding_model="fake-embed",
        index_version="idx-1",
        page_count=3,
        error_message=None,
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )
    chunk = ChunkRecord(
        id=chunk_id,
        document_id="doc-1",
        parent_id=parent.id if parent else None,
        collection_id="col-1",
        ordinal=0,
        text=child_text,
        original_filename="paper.txt",
        content_hash="ab" * 32,
        section_title="Intro",
        page_start=1,
        page_end=1,
        parser_version="txt-v1",
        chunker_version="word-v1",
        embedding_model="fake-embed",
        index_version="idx-1",
        origin=DocumentOrigin.UPLOADED,
        bbox_x0=None,
        bbox_y0=None,
        bbox_x1=None,
        bbox_y1=None,
        created_at="2026-01-01T00:00:00Z",
    )
    return chunk, document


def _parent(parent_id: str, text: str) -> ParentSectionRecord:
    return ParentSectionRecord(
        id=parent_id,
        document_id="doc-1",
        ordinal=0,
        section_title="Intro",
        page_start=1,
        page_end=2,
        text=text,
        created_at="2026-01-01T00:00:00Z",
    )


def _candidate(
    chunk_id: str, *, parent: ParentSectionRecord | None, child_text: str, rrf: float
) -> CandidateInput:
    chunk, document = _record_pair(chunk_id, parent=parent, child_text=child_text)
    return CandidateInput(
        chunk=chunk,
        document=document,
        parent=parent,
        title="A Paper",
        dense_rank=1,
        dense_score=0.9,
        lexical_rank=None,
        lexical_score=None,
        rrf_score=rrf,
    )


def test_build_evidence_oversized_parent_falls_back_to_child() -> None:
    parent = _parent("p1", "parentword " * 100)
    candidate = _candidate("c1", parent=parent, child_text="childword", rrf=0.03)
    bundle = build_evidence([candidate], limit=6, token_budget=10)
    assert bundle.items[0].text_kind == "child"
    assert bundle.items[0].text == "childword"
    assert bundle.truncated is False


def test_build_evidence_truncates_first_oversized_child_and_records_it() -> None:
    candidate = _candidate(
        "c1", parent=None, child_text="one two three four five six", rrf=0.03
    )
    later = _candidate("c2", parent=None, child_text="later words here", rrf=0.02)
    bundle = build_evidence([candidate, later], limit=6, token_budget=3)
    assert len(bundle.items) == 1
    assert bundle.items[0].truncated is True
    assert bundle.items[0].text == "one two three"
    assert bundle.truncated is True
    assert bundle.estimated_tokens <= 3


def test_build_evidence_skips_later_over_budget_candidates() -> None:
    first = _candidate("c1", parent=None, child_text="one two three", rrf=0.03)
    second = _candidate("c2", parent=None, child_text="four five six seven", rrf=0.02)
    bundle = build_evidence([first, second], limit=6, token_budget=4)
    assert [item.chunk_id for item in bundle.items] == ["c1"]
    assert bundle.skipped_for_budget == 1
    assert bundle.truncated is True
    assert bundle.estimated_tokens == 3


def test_build_evidence_parent_dedupe_and_child_fallback() -> None:
    parent = _parent("p1", "shared parent body text")
    first = _candidate("c1", parent=parent, child_text="child one", rrf=0.03)
    second = _candidate("c2", parent=parent, child_text="child two", rrf=0.02)
    bundle = build_evidence([first, second], limit=6, token_budget=100)
    assert bundle.items[0].text_kind == "parent"
    assert bundle.items[0].text == "shared parent body text"
    assert bundle.items[1].text_kind == "child"
    assert bundle.items[1].parent_label == bundle.items[0].label
    assert [i.label for i in bundle.items] == ["E1", "E2"]
    assert bundle.items[0].title == "A Paper"
    assert bundle.items[0].page_start == 1


def test_lexical_search_sql_filters_ready_active_version(
    tmp_path: Path,
    database: Database,
    settings: Settings,
    embedder: FakeEmbedder,
    vector_index: FakeVectorIndex,
) -> None:
    ready_id = _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "ready.txt",
        b"sqlprobe ready chunk body",
    )
    pending_id = _seed(
        tmp_path,
        database,
        settings,
        embedder,
        vector_index,
        "pending.txt",
        b"sqlprobe pending chunk body",
        index=False,
    )
    active = IndexManifestRepository(database).get_active()
    assert active is not None
    repo = DocumentRepository(database)
    hits = repo.lexical_search(
        build_fts_match_query("sqlprobe"), index_version=active.index_version
    )
    hit_ids = {chunk_id for chunk_id, _score in hits}
    ready_chunk_ids = {c.id for c in _chunks(database, ready_id)}
    pending_chunk_ids = {c.id for c in _chunks(database, pending_id)}
    assert hit_ids == ready_chunk_ids
    assert hit_ids.isdisjoint(pending_chunk_ids)
    # Empty document-id scope is an explicit empty result, not "all".
    assert (
        repo.lexical_search(
            build_fts_match_query("sqlprobe"),
            index_version=active.index_version,
            document_ids=[],
        )
        == []
    )


def test_fts5_availability_probe_is_explicit(database: Database) -> None:
    # The probe reports capability honestly (no silent fallback elsewhere).
    with database.connection() as conn:
        assert fts5_available(conn) is True

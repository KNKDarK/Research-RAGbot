"""Phase 7A cooperative background-gate tests for indexing.

Covers: checkpoint waiting with job-lease heartbeats (job cannot be
stolen while waiting), LeaseLostError when the job lease is lost
mid-wait, full deferral-then-resume through ``index_document`` with a
real SQLite gate on a second connection, an already-started batch
completing while the next batch waits, and the opt-in two-process
smoke (separate interpreter process holding a real lease). Fake
providers only; no real embedding model or Qdrant.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.ingestion.indexing import IndexingService, LeaseLostError
from ragbot.ingestion.worker import IngestionWorker
from ragbot.runtime.leases import LeaseBackgroundGate
from ragbot.runtime.metrics import RuntimeMetrics
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.jobs import IngestionJobRepository
from ragbot.storage.runtime_leases import RuntimeLeaseRepository
from ragbot.storage.states import DocumentStatus
from tests.unit.fakes import FakeEmbedder, FakeVectorIndex
from tests.unit.test_multi_paper_generation import _body


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_EMBED_MODEL": "fake-embed",
            "RAG_BACKGROUND_POLL_INTERVAL_SECONDS": "0.01",
            "RAG_EMBEDDING_BATCH_SIZE": "4",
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


def _parked(tmp_path: Path, database: Database, settings: Settings) -> tuple[str, str]:
    incoming = tmp_path / "incoming"
    incoming.mkdir(exist_ok=True)
    path = incoming / "paper.txt"
    path.write_bytes(("# Paper\n" + _body("zephyrquill")).encode())
    importer = DocumentImportService(
        database, ContentAddressedFileStore(settings.resolved_files_dir)
    )
    result = importer.import_path(path, origin=DocumentOrigin.UPLOADED)
    assert IngestionWorker(database, settings).run_until_idle() == 1
    document = DocumentRepository(database).get_document(result.document.id)
    assert document is not None
    assert document.status is DocumentStatus.AWAITING_INDEXING
    assert result.job is not None
    return result.document.id, result.job.id


def _claim(database: Database, worker_id: str = "w1") -> str:
    job = IngestionJobRepository(database).claim_next_indexing_job(
        worker_id=worker_id, lease_seconds=300
    )
    assert job is not None
    return job.id


class _StubGate:
    """Deferred for the first ``defer_polls`` polls, then open."""

    def __init__(self, defer_polls: int, on_poll: Any = None) -> None:
        self._remaining = defer_polls
        self._on_poll = on_poll
        self.polls = 0

    def background_deferred(self) -> bool:
        self.polls += 1
        if self._on_poll is not None:
            self._on_poll(self.polls)
        if self._remaining > 0:
            self._remaining -= 1
            return True
        return False


# ---------------------------------------------------------------------------
# Checkpoint unit behavior
# ---------------------------------------------------------------------------


def test_wait_without_gate_is_noop(
    tmp_path: Path, database: Database, settings: Settings
) -> None:
    _parked(tmp_path, database, settings)
    job_id = _claim(database)
    service = IndexingService(database, settings, FakeEmbedder(), FakeVectorIndex())
    started = time.monotonic()
    service._wait_for_background_slot(job_id, "w1")
    assert time.monotonic() - started < 0.5


def test_wait_heartbeats_job_lease_and_records_deferral(
    tmp_path: Path, database: Database, settings: Settings
) -> None:
    _parked(tmp_path, database, settings)
    job_id = _claim(database)
    jobs = IngestionJobRepository(database)
    before = jobs.get_job(job_id)
    assert before is not None and before.heartbeat_at is not None

    metrics = RuntimeMetrics()
    gate = _StubGate(defer_polls=3)
    service = IndexingService(
        database,
        settings,
        FakeEmbedder(),
        FakeVectorIndex(),
        background_gate=gate,
        metrics=metrics,
    )
    service._wait_for_background_slot(job_id, "w1")
    assert gate.polls == 4  # 3 deferred + 1 clear
    after = jobs.get_job(job_id)
    assert after is not None
    # Lease was heartbeated while waiting (expiry pushed out) — the job
    # cannot be stolen by stale-lease recovery during deferral.
    assert after.lease_expires_at is not None and before.lease_expires_at is not None
    assert after.lease_expires_at >= before.lease_expires_at
    snapshot = metrics.snapshot()
    assert snapshot["background_embedding"]["deferral_episodes"] == 1
    assert snapshot["background_embedding"]["deferred_total_seconds"] >= 0.02


def test_wait_raises_lease_lost_when_job_stolen(
    tmp_path: Path, database: Database, settings: Settings
) -> None:
    _parked(tmp_path, database, settings)
    job_id = _claim(database)
    jobs = IngestionJobRepository(database)

    def steal(poll: int) -> None:
        if poll == 2:
            assert jobs.release_job(job_id, worker_id="w1")

    service = IndexingService(
        database,
        settings,
        FakeEmbedder(),
        FakeVectorIndex(),
        background_gate=_StubGate(defer_polls=10, on_poll=steal),
    )
    with pytest.raises(LeaseLostError):
        service._wait_for_background_slot(job_id, "w1")


# ---------------------------------------------------------------------------
# Full index_document deferral (real SQLite gate, second connection)
# ---------------------------------------------------------------------------


class _LeaseFlippingEmbedder(FakeEmbedder):
    """Acquires an interactive lease on the Nth embed call and
    releases it shortly after (simulating a foreground generation
    that starts/stops mid-indexing)."""

    def __init__(
        self,
        repo: RuntimeLeaseRepository,
        *,
        acquire_on_call: int = 1,
        release_after: float = 0.25,
    ) -> None:
        super().__init__(dimension=4)
        self._repo = repo
        self._acquire_on_call = acquire_on_call
        self._release_after = release_after
        self._timer: threading.Timer | None = None

    def embed(self, texts: Any, *, batch_size: int | None = None) -> list[list[float]]:
        if len(self.calls) + 1 == self._acquire_on_call:
            self._repo.acquire(
                lease_id="fg-mid",
                request_id="chat:req",
                owner="api:req",
                ttl_seconds=60,
            )
            self._timer = threading.Timer(
                self._release_after, lambda: self._repo.release("fg-mid")
            )
            self._timer.start()
        return super().embed(texts, batch_size=batch_size)


def test_index_document_defers_then_resumes(
    tmp_path: Path, database: Database, settings: Settings
) -> None:
    document_id, _ = _parked(tmp_path, database, settings)
    job_id = _claim(database)
    # Foreground lease held from a *separate* connection (the API
    # process in production), released shortly after indexing starts.
    other = Database(settings.resolved_database_path)
    writer_repo = RuntimeLeaseRepository(other)
    writer_repo.acquire(
        lease_id="fg-early", request_id="chat:req", owner="api:req", ttl_seconds=60
    )
    release_timer = threading.Timer(0.2, lambda: writer_repo.release("fg-early"))
    release_timer.start()

    metrics = RuntimeMetrics()
    gate = LeaseBackgroundGate(RuntimeLeaseRepository(database), metrics)
    embedder = FakeEmbedder(dimension=4)
    vector_index = FakeVectorIndex()
    service = IndexingService(
        database,
        settings,
        embedder,
        vector_index,
        background_gate=gate,
        metrics=metrics,
    )
    service.index_document(job_id=job_id, document_id=document_id, worker_id="w1")
    release_timer.join(timeout=5)

    document = DocumentRepository(database).get_document(document_id)
    assert document is not None
    assert document.status is DocumentStatus.READY
    assert embedder.calls  # embedding happened after resuming
    snapshot = metrics.snapshot()
    assert snapshot["background_embedding"]["deferral_episodes"] >= 1
    assert snapshot["operations"]["embedding_batch"]["count"] >= 1


def test_started_batch_completes_next_batch_waits(
    tmp_path: Path, database: Database, settings: Settings
) -> None:
    document_id, _ = _parked(tmp_path, database, settings)
    job_id = _claim(database)
    repo = RuntimeLeaseRepository(database)
    metrics = RuntimeMetrics()
    gate = LeaseBackgroundGate(repo, metrics)
    embedder = _LeaseFlippingEmbedder(repo, acquire_on_call=1, release_after=0.3)
    vector_index = FakeVectorIndex()
    service = IndexingService(
        database,
        settings,
        embedder,
        vector_index,
        background_gate=gate,
        metrics=metrics,
    )
    service.index_document(job_id=job_id, document_id=document_id, worker_id="w1")
    if embedder._timer is not None:
        embedder._timer.join(timeout=5)

    document = DocumentRepository(database).get_document(document_id)
    assert document is not None and document.status is DocumentStatus.READY
    # Batch 1 started (and completed) before the lease appeared;
    # later batches waited, then resumed — every chunk got embedded.
    chunks = DocumentRepository(database).list_chunks(document_id)
    assert chunks
    # Every chunk text was embedded (plus possibly the one-text
    # dimension probe ensure_active_index performs on first use).
    embedded_texts = {text for call in embedder.calls for text in call}
    assert embedded_texts >= {chunk.text for chunk in chunks}
    assert metrics.snapshot()["background_embedding"]["deferral_episodes"] >= 1
    assert repo.list_active() == []


def test_index_document_without_gate_unchanged(
    tmp_path: Path, database: Database, settings: Settings
) -> None:
    document_id, _ = _parked(tmp_path, database, settings)
    job_id = _claim(database)
    service = IndexingService(database, settings, FakeEmbedder(), FakeVectorIndex())
    service.index_document(job_id=job_id, document_id=document_id, worker_id="w1")
    document = DocumentRepository(database).get_document(document_id)
    assert document is not None and document.status is DocumentStatus.READY


# ---------------------------------------------------------------------------
# Opt-in two-process smoke: a separate interpreter holds a real lease
# ---------------------------------------------------------------------------

_TWO_PROCESS_SCRIPT = """
import sys, time
from pathlib import Path
sys.path.insert(0, {backend!r})
from ragbot.storage.database import Database
from ragbot.storage.runtime_leases import RuntimeLeaseRepository

db_path, acquired_flag, release_flag = sys.argv[1:4]
repo = RuntimeLeaseRepository(Database(Path(db_path)))
repo.acquire(lease_id="smoke-lease", request_id="smoke:req", owner="smoke", ttl_seconds=600)
Path(acquired_flag).write_text("acquired")
deadline = time.monotonic() + 30
while time.monotonic() < deadline and not Path(release_flag).exists():
    time.sleep(0.02)
repo.heartbeat("smoke-lease", ttl_seconds=600)
repo.release("smoke-lease")
"""


@pytest.mark.skipif(
    os.environ.get("RAGBOT_TWO_PROCESS_SMOKE") != "1",
    reason="opt-in two-process smoke (set RAGBOT_TWO_PROCESS_SMOKE=1)",
)
def test_two_process_lease_visibility(
    tmp_path: Path, database: Database, settings: Settings
) -> None:
    backend = Path(__file__).resolve().parents[2]
    acquired = tmp_path / "acquired.flag"
    release = tmp_path / "release.flag"
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _TWO_PROCESS_SCRIPT.format(backend=str(backend)),
            str(settings.resolved_database_path),
            str(acquired),
            str(release),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30
        while not acquired.exists() and time.monotonic() < deadline:
            if process.poll() is not None:
                _, stderr = process.communicate(timeout=5)
                raise AssertionError(f"child exited early: {stderr}")
            time.sleep(0.02)
        assert acquired.exists()
        gate = LeaseBackgroundGate(RuntimeLeaseRepository(database))  # type: ignore[arg-type]
        assert gate.background_deferred() is True
        release.write_text("go")
        process.wait(timeout=30)
        assert gate.background_deferred() is False
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)

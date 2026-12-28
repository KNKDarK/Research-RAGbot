"""Ingestion-job persistence and lifecycle timestamps.

Timestamps/attempts are bookkeeping derived from validated transitions
in :mod:`ragbot.storage.states` — never free-form updates: ``started_at``
is stamped when a job first leaves ``queued``, ``finished_at`` on entry
to a terminal state, and a retry (``failed``/``cancelled → queued``)
clears both and increments ``attempts``. The schema additionally
guarantees at most one active job per document (partial unique index).

Durable leasing (Phase 2 worker): a job row in ``queued`` may carry a
lease (``leased_by``/``lease_expires_at``/``heartbeat_at``). Claiming is
a single ``BEGIN IMMEDIATE`` transaction, so two workers can never
claim the same job; heartbeats extend the lease only for its owner.
Terminal, retry-to-queued, and parked ``awaiting_indexing`` transitions
release the lease. Expired leases are recovered by
:meth:`recover_stale_jobs` — never silently ignored.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from ragbot.storage.database import Database, utc_now_iso
from ragbot.storage.records import IngestionJobRecord
from ragbot.storage.states import IngestionJobStatus, validate_job_transition

__all__ = ["IngestionJobRepository"]

_VALID_KINDS = {"ingest", "reindex"}
_TERMINAL = {
    IngestionJobStatus.SUCCEEDED,
    IngestionJobStatus.FAILED,
    IngestionJobStatus.CANCELLED,
}
_NON_TERMINAL = {
    IngestionJobStatus.QUEUED,
    IngestionJobStatus.PARSING,
    IngestionJobStatus.CHUNKING,
    IngestionJobStatus.AWAITING_INDEXING,
    IngestionJobStatus.EMBEDDING,
    IngestionJobStatus.INDEXING,
}


def _iso_z(moment: datetime) -> str:
    aware = moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)
    return aware.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _insert_job_row(
    conn: sqlite3.Connection,
    *,
    job_id: str,
    kind: str,
    document_id: str | None,
    metadata: Mapping[str, Any] | None,
    now: str,
) -> None:
    """Insert one queued job row (shared by create_job and atomic import)."""
    conn.execute(
        "INSERT INTO ingestion_jobs (id, document_id, kind, status, "
        "attempts, error_message, metadata_json, started_at, "
        "finished_at, leased_by, lease_expires_at, heartbeat_at, "
        "created_at, updated_at) "
        "VALUES (?, ?, ?, 'queued', 0, NULL, ?, NULL, NULL, NULL, NULL, NULL, ?, ?)",
        (job_id, document_id, kind, json.dumps(dict(metadata or {})), now, now),
    )


class IngestionJobRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    def create_job(
        self,
        *,
        job_id: str,
        kind: str,
        document_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> IngestionJobRecord:
        if kind not in _VALID_KINDS:
            raise ValueError(
                f"kind must be one of {sorted(_VALID_KINDS)}, got {kind!r}"
            )
        now = utc_now_iso()
        with self._database.connection() as conn, self._database.transaction(conn):
            _insert_job_row(
                conn,
                job_id=job_id,
                kind=kind,
                document_id=document_id,
                metadata=metadata,
                now=now,
            )
            row = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE id = ?", (job_id,)
            ).fetchone()
        return IngestionJobRecord.from_row(row)

    def get_job(self, job_id: str) -> IngestionJobRecord | None:
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE id = ?", (job_id,)
            ).fetchone()
        return IngestionJobRecord.from_row(row) if row is not None else None

    def list_jobs(
        self,
        *,
        document_id: str | None = None,
        status: IngestionJobStatus | str | None = None,
        limit: int = 100,
    ) -> list[IngestionJobRecord]:
        if limit <= 0:
            raise ValueError("limit must be > 0")
        clauses: list[str] = []
        params: list[object] = []
        if document_id is not None:
            clauses.append("document_id = ?")
            params.append(document_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(IngestionJobStatus(status).value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._database.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM ingestion_jobs {where} ORDER BY created_at, id LIMIT ?",
                (*params, limit),
            ).fetchall()
        return [IngestionJobRecord.from_row(row) for row in rows]

    def transition_job(
        self,
        job_id: str,
        target: IngestionJobStatus | str,
        *,
        error_message: str | None = None,
    ) -> IngestionJobRecord:
        """Validated transition with lifecycle bookkeeping (see module doc)."""
        target_status = IngestionJobStatus(target)
        with self._database.connection() as conn, self._database.transaction(conn):
            row = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE id = ?", (job_id,)
            ).fetchone()
            if row is None:
                raise LookupError(f"ingestion job {job_id!r} not found")
            current = IngestionJobStatus(row["status"])
            validate_job_transition(current, target_status)
            if target_status is IngestionJobStatus.FAILED and not (
                error_message and error_message.strip()
            ):
                raise ValueError("transitioning a job to failed requires error_message")
            now = utc_now_iso()
            is_retry = target_status is IngestionJobStatus.QUEUED and current in (
                IngestionJobStatus.FAILED,
                IngestionJobStatus.CANCELLED,
            )
            attempts = int(row["attempts"]) + (1 if is_retry else 0)
            started_at = row["started_at"]
            if is_retry:
                started_at = None
            elif (
                current is IngestionJobStatus.QUEUED
                and target_status not in _TERMINAL
                and started_at is None
            ):
                started_at = now
            finished_at = now if target_status in _TERMINAL else None
            if (
                target_status is IngestionJobStatus.FAILED
                or target_status is IngestionJobStatus.CANCELLED
            ):
                new_error = error_message.strip() if error_message else None
            elif target_status in (
                IngestionJobStatus.SUCCEEDED,
                IngestionJobStatus.QUEUED,
            ):
                new_error = None
            else:
                new_error = row["error_message"]
            # Terminal, retry-to-queued, and parked awaiting-indexing
            # transitions release the worker lease; active pipeline
            # steps keep it (the owning worker heartbeats it).
            clear_lease = target_status in _TERMINAL or target_status in (
                IngestionJobStatus.QUEUED,
                IngestionJobStatus.AWAITING_INDEXING,
            )
            leased_by = None if clear_lease else row["leased_by"]
            lease_expires_at = None if clear_lease else row["lease_expires_at"]
            heartbeat_at = None if clear_lease else row["heartbeat_at"]
            conn.execute(
                "UPDATE ingestion_jobs SET status = ?, attempts = ?, "
                "error_message = ?, started_at = ?, finished_at = ?, "
                "leased_by = ?, lease_expires_at = ?, heartbeat_at = ?, "
                "updated_at = ? WHERE id = ? AND status = ?",
                (
                    target_status.value,
                    attempts,
                    new_error,
                    started_at,
                    finished_at,
                    leased_by,
                    lease_expires_at,
                    heartbeat_at,
                    now,
                    job_id,
                    current.value,
                ),
            )
            updated = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE id = ?", (job_id,)
            ).fetchone()
            return IngestionJobRecord.from_row(updated)

    def get_latest_job_for_document(
        self, document_id: str
    ) -> IngestionJobRecord | None:
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE document_id = ? "
                "ORDER BY created_at DESC, id DESC LIMIT 1",
                (document_id,),
            ).fetchone()
        return IngestionJobRecord.from_row(row) if row is not None else None

    # -- durable leasing -------------------------------------------------------

    def claim_next_job(
        self,
        *,
        worker_id: str,
        lease_seconds: int = 120,
        now: datetime | None = None,
    ) -> IngestionJobRecord | None:
        """Atomically lease the oldest claimable queued job, or ``None``.

        Claimable means ``queued`` with no lease or an expired lease.
        The claim is one ``BEGIN IMMEDIATE`` transaction (select +
        conditional update), so concurrent workers cannot both win.
        """
        if not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string")
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be > 0")
        moment = now or datetime.now(UTC)
        now_iso = _iso_z(moment)
        expires_iso = _iso_z(moment + timedelta(seconds=lease_seconds))
        with self._database.connection() as conn, self._database.transaction(conn):
            row = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE status = 'queued' "
                "AND (leased_by IS NULL OR lease_expires_at IS NULL "
                "OR lease_expires_at <= ?) "
                "ORDER BY created_at, id LIMIT 1",
                (now_iso,),
            ).fetchone()
            if row is None:
                return None
            cursor = conn.execute(
                "UPDATE ingestion_jobs SET leased_by = ?, "
                "lease_expires_at = ?, heartbeat_at = ?, updated_at = ? "
                "WHERE id = ? AND status = 'queued' "
                "AND (leased_by IS NULL OR lease_expires_at IS NULL "
                "OR lease_expires_at <= ?)",
                (worker_id, expires_iso, now_iso, now_iso, row["id"], now_iso),
            )
            if cursor.rowcount != 1:
                return None
            claimed = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE id = ?", (row["id"],)
            ).fetchone()
        return IngestionJobRecord.from_row(claimed) if claimed is not None else None

    def claim_next_indexing_job(
        self,
        *,
        worker_id: str,
        lease_seconds: int = 300,
        now: datetime | None = None,
    ) -> IngestionJobRecord | None:
        """Atomically lease the oldest claimable ``awaiting_indexing`` job.

        Phase 3 resume point: the *same* ingest job parked by the
        parsing worker is claimed here (status stays
        ``awaiting_indexing`` until the worker transitions it to
        ``embedding`` under this lease). Transactionally excluded from
        the parsing claim, so two workers can never index the same
        document concurrently.
        """
        if not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string")
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be > 0")
        moment = now or datetime.now(UTC)
        now_iso = _iso_z(moment)
        expires_iso = _iso_z(moment + timedelta(seconds=lease_seconds))
        with self._database.connection() as conn, self._database.transaction(conn):
            row = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE status = 'awaiting_indexing' "
                "AND (leased_by IS NULL OR lease_expires_at IS NULL "
                "OR lease_expires_at <= ?) "
                "ORDER BY created_at, id LIMIT 1",
                (now_iso,),
            ).fetchone()
            if row is None:
                return None
            cursor = conn.execute(
                "UPDATE ingestion_jobs SET leased_by = ?, "
                "lease_expires_at = ?, heartbeat_at = ?, updated_at = ? "
                "WHERE id = ? AND status = 'awaiting_indexing' "
                "AND (leased_by IS NULL OR lease_expires_at IS NULL "
                "OR lease_expires_at <= ?)",
                (worker_id, expires_iso, now_iso, now_iso, row["id"], now_iso),
            )
            if cursor.rowcount != 1:
                return None
            claimed = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE id = ?", (row["id"],)
            ).fetchone()
        return IngestionJobRecord.from_row(claimed) if claimed is not None else None

    def heartbeat_job(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_seconds: int = 120,
        now: datetime | None = None,
    ) -> bool:
        """Extend the owner's lease. False if this worker no longer owns it."""
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be > 0")
        moment = now or datetime.now(UTC)
        now_iso = _iso_z(moment)
        expires_iso = _iso_z(moment + timedelta(seconds=lease_seconds))
        with self._database.connection() as conn, self._database.transaction(conn):
            cursor = conn.execute(
                "UPDATE ingestion_jobs SET lease_expires_at = ?, "
                "heartbeat_at = ?, updated_at = ? "
                "WHERE id = ? AND leased_by = ? "
                "AND status IN ('queued', 'parsing', 'chunking', "
                "'awaiting_indexing', 'embedding', 'indexing')",
                (expires_iso, now_iso, now_iso, job_id, worker_id),
            )
            return cursor.rowcount == 1

    def release_job(self, job_id: str, *, worker_id: str) -> bool:
        """Clear the lease iff ``worker_id`` owns it. Returns whether it did."""
        with self._database.connection() as conn, self._database.transaction(conn):
            cursor = conn.execute(
                "UPDATE ingestion_jobs SET leased_by = NULL, "
                "lease_expires_at = NULL, heartbeat_at = NULL, "
                "updated_at = ? WHERE id = ? AND leased_by = ?",
                (utc_now_iso(), job_id, worker_id),
            )
            return cursor.rowcount == 1

    def recover_stale_jobs(
        self,
        *,
        max_attempts: int = 3,
        now: datetime | None = None,
    ) -> list[IngestionJobRecord]:
        """Recover jobs whose lease expired (simulated-crash handling).

        Each stale job is failed (validated edge, lease owner and expiry
        preserved in ``metadata.last_recovery_error``) and then, while
        attempts remain, requeued with ``attempts`` incremented; once
        ``max_attempts`` is reached it stays ``failed`` for an operator.
        """
        if max_attempts <= 0:
            raise ValueError("max_attempts must be > 0")
        moment = now or datetime.now(UTC)
        now_iso = _iso_z(moment)
        statuses = ", ".join(f"'{status.value}'" for status in sorted(_NON_TERMINAL))
        recovered_ids: list[str] = []
        with self._database.connection() as conn, self._database.transaction(conn):
            stale = conn.execute(
                "SELECT * FROM ingestion_jobs "
                f"WHERE status IN ({statuses}) AND leased_by IS NOT NULL "
                "AND lease_expires_at IS NOT NULL AND lease_expires_at < ? "
                "ORDER BY created_at, id",
                (now_iso,),
            ).fetchall()
            for row in stale:
                current = IngestionJobStatus(row["status"])
                validate_job_transition(current, IngestionJobStatus.FAILED)
                attempts = int(row["attempts"]) + 1
                exhausted = attempts >= max_attempts
                if not exhausted:
                    validate_job_transition(
                        IngestionJobStatus.FAILED, IngestionJobStatus.QUEUED
                    )
                metadata = json.loads(row["metadata_json"] or "{}")
                if not isinstance(metadata, dict):
                    metadata = {}
                message = (
                    f"stale lease recovered: worker {row['leased_by']!r} "
                    f"lease expired at {row['lease_expires_at']} "
                    f"in state {current.value!r}"
                )
                metadata["last_recovery_error"] = message
                target = (
                    IngestionJobStatus.FAILED
                    if exhausted
                    else IngestionJobStatus.QUEUED
                )
                cursor = conn.execute(
                    "UPDATE ingestion_jobs SET status = ?, attempts = ?, "
                    "error_message = ?, metadata_json = ?, started_at = ?, "
                    "finished_at = ?, leased_by = NULL, "
                    "lease_expires_at = NULL, heartbeat_at = NULL, "
                    "updated_at = ? WHERE id = ? AND status = ?",
                    (
                        target.value,
                        attempts,
                        None if exhausted is False else message,
                        json.dumps(metadata),
                        None if not exhausted else row["started_at"],
                        None if not exhausted else now_iso,
                        now_iso,
                        row["id"],
                        current.value,
                    ),
                )
                if cursor.rowcount == 1:
                    recovered_ids.append(str(row["id"]))
        recovered: list[IngestionJobRecord] = []
        for job_id in recovered_ids:
            record = self.get_job(job_id)
            if record is not None:
                recovered.append(record)
        return recovered

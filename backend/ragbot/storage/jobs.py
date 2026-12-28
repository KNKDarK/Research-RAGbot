"""Ingestion-job persistence and lifecycle timestamps.

Timestamps/attempts are bookkeeping derived from validated transitions
in :mod:`ragbot.storage.states` — never free-form updates: ``started_at``
is stamped when a job first leaves ``queued``, ``finished_at`` on entry
to a terminal state, and a retry (``failed``/``cancelled → queued``)
clears both and increments ``attempts``. The schema additionally
guarantees at most one active job per document (partial unique index).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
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
        with self._database.connection() as conn:
            with self._database.transaction(conn):
                conn.execute(
                    "INSERT INTO ingestion_jobs (id, document_id, kind, status, "
                    "attempts, error_message, metadata_json, started_at, "
                    "finished_at, created_at, updated_at) "
                    "VALUES (?, ?, ?, 'queued', 0, NULL, ?, NULL, NULL, ?, ?)",
                    (
                        job_id,
                        document_id,
                        kind,
                        json.dumps(dict(metadata or {})),
                        now,
                        now,
                    ),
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
        with self._database.connection() as conn:
            with self._database.transaction(conn):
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
                    raise ValueError(
                        "transitioning a job to failed requires error_message"
                    )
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
                conn.execute(
                    "UPDATE ingestion_jobs SET status = ?, attempts = ?, "
                    "error_message = ?, started_at = ?, finished_at = ?, "
                    "updated_at = ? WHERE id = ? AND status = ?",
                    (
                        target_status.value,
                        attempts,
                        new_error,
                        started_at,
                        finished_at,
                        now,
                        job_id,
                        current.value,
                    ),
                )
            updated = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE id = ?", (job_id,)
            ).fetchone()
        return IngestionJobRecord.from_row(updated)

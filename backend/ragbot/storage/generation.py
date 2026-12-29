"""Durable generation-request persistence (Phase 4B).

A ``generation_requests`` row is created (``running``) when a streamed
answer starts and finished exactly once with a terminal status.
``UNIQUE(chat_id, client_request_id)`` is the idempotency key: client
retries with the same key resolve to the existing row instead of
duplicating messages, and reuse of the key with a different payload
is detectable by comparing the stored query/scope.

Startup reconciliation: any row still ``running`` when a process
starts belonged to a dead process — ``reconcile_running`` marks them
``interrupted`` (never ``completed``).
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from ragbot.storage.database import Database, utc_now_iso
from ragbot.storage.records import GenerationRequestRecord
from ragbot.storage.states import (
    GenerationRequestStatus,
    validate_generation_request_transition,
)

__all__ = ["GenerationRequestRepository"]


class GenerationRequestRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    def create_request(
        self,
        *,
        request_id: str,
        chat_id: str,
        client_request_id: str,
        user_message_id: str,
        query: str,
        document_ids: Sequence[str] | None,
        origin: str | None,
        evidence_limit: int | None,
        model: str | None,
        mode: str = "single_paper",
        subquestions: Sequence[str] | None = None,
        matrix_hash: str | None = None,
    ) -> GenerationRequestRecord:
        now = utc_now_iso()
        with self._database.connection() as conn:
            with self._database.transaction(conn):
                conn.execute(
                    "INSERT INTO generation_requests (id, chat_id, "
                    "client_request_id, user_message_id, assistant_message_id, "
                    "query, document_ids_json, origin, evidence_limit, status, "
                    "model, error_message, warnings_json, created_at, "
                    "finished_at, mode, subquestions_json, matrix_hash) "
                    "VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, "
                    "'running', ?, NULL, '[]', ?, NULL, ?, ?, ?)",
                    (
                        request_id,
                        chat_id,
                        client_request_id,
                        user_message_id,
                        query,
                        json.dumps(list(document_ids))
                        if document_ids is not None
                        else None,
                        origin,
                        evidence_limit,
                        model,
                        now,
                        mode,
                        json.dumps(list(subquestions))
                        if subquestions is not None
                        else None,
                        matrix_hash,
                    ),
                )
            row = conn.execute(
                "SELECT * FROM generation_requests WHERE id = ?", (request_id,)
            ).fetchone()
        return GenerationRequestRecord.from_row(row)

    def get_request(self, request_id: str) -> GenerationRequestRecord | None:
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT * FROM generation_requests WHERE id = ?", (request_id,)
            ).fetchone()
        return GenerationRequestRecord.from_row(row) if row is not None else None

    def get_by_client_request_id(
        self, chat_id: str, client_request_id: str
    ) -> GenerationRequestRecord | None:
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT * FROM generation_requests "
                "WHERE chat_id = ? AND client_request_id = ?",
                (chat_id, client_request_id),
            ).fetchone()
        return GenerationRequestRecord.from_row(row) if row is not None else None

    def finish_request(
        self,
        request_id: str,
        *,
        status: GenerationRequestStatus,
        assistant_message_id: str | None = None,
        error_message: str | None = None,
        warnings: Sequence[str] = (),
        rounds_used: int | None = None,
        coverage: dict[str, object] | None = None,
    ) -> GenerationRequestRecord:
        """Move a running request to a terminal state (exactly once)."""
        if status is GenerationRequestStatus.RUNNING:
            raise ValueError("status must be a terminal generation status")
        with self._database.connection() as conn:
            with self._database.transaction(conn):
                row = conn.execute(
                    "SELECT * FROM generation_requests WHERE id = ?",
                    (request_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(request_id)
                validate_generation_request_transition(
                    GenerationRequestStatus(row["status"]), status
                )
                conn.execute(
                    "UPDATE generation_requests SET status = ?, "
                    "assistant_message_id = COALESCE(?, assistant_message_id), "
                    "error_message = ?, warnings_json = ?, finished_at = ?, "
                    "rounds_used = COALESCE(?, rounds_used), "
                    "coverage_json = COALESCE(?, coverage_json) "
                    "WHERE id = ?",
                    (
                        status.value,
                        assistant_message_id,
                        error_message,
                        json.dumps(list(warnings)),
                        utc_now_iso(),
                        rounds_used,
                        json.dumps(coverage) if coverage is not None else None,
                        request_id,
                    ),
                )
            row = conn.execute(
                "SELECT * FROM generation_requests WHERE id = ?", (request_id,)
            ).fetchone()
        return GenerationRequestRecord.from_row(row)

    def list_by_chat(
        self, chat_id: str, *, limit: int = 100, offset: int = 0
    ) -> list[GenerationRequestRecord]:
        if limit <= 0:
            raise ValueError("limit must be > 0")
        if offset < 0:
            raise ValueError("offset must be >= 0")
        with self._database.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM generation_requests WHERE chat_id = ? "
                "ORDER BY created_at, id LIMIT ? OFFSET ?",
                (chat_id, limit, offset),
            ).fetchall()
        return [GenerationRequestRecord.from_row(row) for row in rows]

    def list_running(self) -> list[GenerationRequestRecord]:
        with self._database.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM generation_requests WHERE status = 'running' "
                "ORDER BY created_at, id"
            ).fetchall()
        return [GenerationRequestRecord.from_row(row) for row in rows]

    def reconcile_running(self) -> list[GenerationRequestRecord]:
        """Mark every still-running request interrupted (dead process)."""
        reconciled: list[GenerationRequestRecord] = []
        for record in self.list_running():
            reconciled.append(
                self.finish_request(
                    record.id,
                    status=GenerationRequestStatus.INTERRUPTED,
                    error_message=(
                        "generation was interrupted by a process restart; "
                        "the answer outcome is unknown and was not recorded "
                        "as completed"
                    ),
                )
            )
        return reconciled

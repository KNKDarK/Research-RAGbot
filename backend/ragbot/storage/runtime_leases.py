"""Durable interactive-activity leases (Phase 7A).

Transient cross-process coordination only: a foreground generation
request registers a short-lived lease so background embedding work
in another process can cooperatively defer. This table is **not**
a second generation-request state machine — ``generation_requests``
remains authoritative for lifecycle/idempotency. Expired rows are
stale by definition (crashed owners recover automatically) and are
reaped opportunistically on acquire/list.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from ragbot.storage.database import Database
from ragbot.storage.records import RuntimeLeaseRecord

__all__ = ["RuntimeLeaseRepository"]


def _iso_z(moment: datetime) -> str:
    aware = moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)
    return aware.astimezone(UTC).isoformat().replace("+00:00", "Z")


class RuntimeLeaseRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    def acquire(
        self,
        *,
        lease_id: str,
        request_id: str,
        owner: str,
        ttl_seconds: int,
        now: datetime | None = None,
    ) -> RuntimeLeaseRecord:
        """Insert a lease (reaping expired rows in the same transaction)."""
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        moment = now or datetime.now(UTC)
        now_iso = _iso_z(moment)
        expires_iso = _iso_z(moment + timedelta(seconds=ttl_seconds))
        with self._database.connection() as conn:
            with self._database.transaction(conn):
                conn.execute(
                    "DELETE FROM runtime_interactive_leases WHERE expires_at <= ?",
                    (now_iso,),
                )
                conn.execute(
                    "INSERT INTO runtime_interactive_leases "
                    "(id, request_id, owner, acquired_at, heartbeat_at, "
                    "expires_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (lease_id, request_id, owner, now_iso, now_iso, expires_iso),
                )
            row = conn.execute(
                "SELECT * FROM runtime_interactive_leases WHERE id = ?",
                (lease_id,),
            ).fetchone()
        assert row is not None
        return RuntimeLeaseRecord.from_row(row)

    def heartbeat(
        self,
        lease_id: str,
        *,
        ttl_seconds: int,
        now: datetime | None = None,
    ) -> bool:
        """Extend a live lease. False if missing or already expired."""
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        moment = now or datetime.now(UTC)
        now_iso = _iso_z(moment)
        expires_iso = _iso_z(moment + timedelta(seconds=ttl_seconds))
        with (
            self._database.connection() as conn,
            self._database.transaction(conn),
        ):
            cursor = conn.execute(
                "UPDATE runtime_interactive_leases "
                "SET heartbeat_at = ?, expires_at = ? "
                "WHERE id = ? AND expires_at > ?",
                (now_iso, expires_iso, lease_id, now_iso),
            )
            return cursor.rowcount == 1

    def release(self, lease_id: str) -> bool:
        """Delete the lease if present. Idempotent."""
        with (
            self._database.connection() as conn,
            self._database.transaction(conn),
        ):
            cursor = conn.execute(
                "DELETE FROM runtime_interactive_leases WHERE id = ?",
                (lease_id,),
            )
            return cursor.rowcount == 1

    def list_active(self, *, now: datetime | None = None) -> list[RuntimeLeaseRecord]:
        """Unexpired leases (expired rows are stale, never active)."""
        moment = now or datetime.now(UTC)
        with self._database.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM runtime_interactive_leases "
                "WHERE expires_at > ? ORDER BY acquired_at, id",
                (_iso_z(moment),),
            ).fetchall()
        return [RuntimeLeaseRecord.from_row(row) for row in rows]

    def reap_expired(self, *, now: datetime | None = None) -> int:
        moment = now or datetime.now(UTC)
        with (
            self._database.connection() as conn,
            self._database.transaction(conn),
        ):
            cursor = conn.execute(
                "DELETE FROM runtime_interactive_leases WHERE expires_at <= ?",
                (_iso_z(moment),),
            )
            return cursor.rowcount

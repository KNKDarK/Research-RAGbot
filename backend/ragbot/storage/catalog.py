"""Index-manifest and key/value settings persistence.

Manifest activation is atomic: in one transaction the previously
active manifest is retired and the target becomes active, so the
schema's one-active partial unique index holds before and after.
Settings values are stored JSON-encoded under ``settings.value_json``;
the repository is the only place that knows that encoding.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from ragbot.storage.database import Database, utc_now_iso
from ragbot.storage.records import IndexManifestRecord, IndexManifestStatus

__all__ = ["IndexManifestRepository", "SettingsRepository"]


class IndexManifestRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    def create_manifest(
        self,
        *,
        manifest_id: str,
        index_version: str,
        embedding_model: str,
        collection_name: str,
        vector_dimension: int | None = None,
        document_count: int = 0,
        vector_count: int = 0,
        metadata: Mapping[str, Any] | None = None,
        status: IndexManifestStatus | str = IndexManifestStatus.BUILDING,
    ) -> IndexManifestRecord:
        manifest_status = IndexManifestStatus(status)
        now = utc_now_iso()
        with self._database.connection() as conn, self._database.transaction(conn):
            conn.execute(
                "INSERT INTO index_manifests (id, index_version, "
                "embedding_model, vector_dimension, collection_name, status, "
                "document_count, vector_count, error_message, metadata_json, "
                "created_at, activated_at, retired_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, NULL)",
                (
                    manifest_id,
                    index_version,
                    embedding_model,
                    vector_dimension,
                    collection_name,
                    manifest_status.value,
                    document_count,
                    vector_count,
                    json.dumps(dict(metadata or {})),
                    now,
                    now if manifest_status is IndexManifestStatus.ACTIVE else None,
                ),
            )
            row = conn.execute(
                "SELECT * FROM index_manifests WHERE id = ?", (manifest_id,)
            ).fetchone()
        return IndexManifestRecord.from_row(row)

    def get_manifest(self, manifest_id: str) -> IndexManifestRecord | None:
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT * FROM index_manifests WHERE id = ?", (manifest_id,)
            ).fetchone()
        return IndexManifestRecord.from_row(row) if row is not None else None

    def get_by_version(self, index_version: str) -> IndexManifestRecord | None:
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT * FROM index_manifests WHERE index_version = ?",
                (index_version,),
            ).fetchone()
        return IndexManifestRecord.from_row(row) if row is not None else None

    def list_manifests(
        self,
        *,
        status: IndexManifestStatus | str | None = None,
        limit: int = 100,
    ) -> list[IndexManifestRecord]:
        if limit <= 0:
            raise ValueError("limit must be > 0")
        with self._database.connection() as conn:
            if status is None:
                rows = conn.execute(
                    "SELECT * FROM index_manifests ORDER BY created_at, id LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM index_manifests WHERE status = ? "
                    "ORDER BY created_at, id LIMIT ?",
                    (str(IndexManifestStatus(status).value), limit),
                ).fetchall()
        return [IndexManifestRecord.from_row(row) for row in rows]

    def update_counts(
        self,
        manifest_id: str,
        *,
        document_count: int,
        vector_count: int,
    ) -> IndexManifestRecord:
        """Record validated document/vector counts for a manifest."""
        if document_count < 0 or vector_count < 0:
            raise ValueError("counts must be >= 0")
        with self._database.connection() as conn, self._database.transaction(conn):
            cursor = conn.execute(
                "UPDATE index_manifests SET document_count = ?, vector_count = ? "
                "WHERE id = ?",
                (document_count, vector_count, manifest_id),
            )
            if cursor.rowcount != 1:
                raise LookupError(f"index manifest {manifest_id!r} not found")
            row = conn.execute(
                "SELECT * FROM index_manifests WHERE id = ?", (manifest_id,)
            ).fetchone()
            return IndexManifestRecord.from_row(row)

    def set_metadata(
        self, manifest_id: str, metadata: Mapping[str, Any]
    ) -> IndexManifestRecord:
        """Replace a manifest's metadata JSON (fingerprint/validation info)."""
        encoded = json.dumps(dict(metadata))
        with self._database.connection() as conn, self._database.transaction(conn):
            cursor = conn.execute(
                "UPDATE index_manifests SET metadata_json = ? WHERE id = ?",
                (encoded, manifest_id),
            )
            if cursor.rowcount != 1:
                raise LookupError(f"index manifest {manifest_id!r} not found")
            row = conn.execute(
                "SELECT * FROM index_manifests WHERE id = ?", (manifest_id,)
            ).fetchone()
        return IndexManifestRecord.from_row(row)

    def reopen_building(self, manifest_id: str) -> IndexManifestRecord:
        """Return a failed build to ``building`` so a rebuild can resume it.

        Rebuilds are idempotent (deterministic point ids, same staging
        collection), so resuming a failed build converges instead of
        needing manual cleanup. Only ``failed -> building`` is allowed.
        """
        with self._database.connection() as conn, self._database.transaction(conn):
            row = conn.execute(
                "SELECT status FROM index_manifests WHERE id = ?", (manifest_id,)
            ).fetchone()
            if row is None:
                raise LookupError(f"index manifest {manifest_id!r} not found")
            if IndexManifestStatus(row["status"]) is not IndexManifestStatus.FAILED:
                raise ValueError(
                    "only a failed manifest can be reopened for rebuild resume "
                    f"(manifest {manifest_id!r} is {row['status']!r})"
                )
            conn.execute(
                "UPDATE index_manifests SET status = 'building', "
                "error_message = NULL WHERE id = ?",
                (manifest_id,),
            )
            updated = conn.execute(
                "SELECT * FROM index_manifests WHERE id = ?", (manifest_id,)
            ).fetchone()
        return IndexManifestRecord.from_row(updated)

    def get_active(self) -> IndexManifestRecord | None:
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT * FROM index_manifests WHERE status = 'active'"
            ).fetchone()
        return IndexManifestRecord.from_row(row) if row is not None else None

    def activate_manifest(self, manifest_id: str) -> IndexManifestRecord:
        """Atomically retire the current active manifest and activate this one."""
        now = utc_now_iso()
        with self._database.connection() as conn:
            with self._database.transaction(conn):
                row = conn.execute(
                    "SELECT status FROM index_manifests WHERE id = ?",
                    (manifest_id,),
                ).fetchone()
                if row is None:
                    raise LookupError(f"index manifest {manifest_id!r} not found")
                current = IndexManifestStatus(row["status"])
                if current is IndexManifestStatus.FAILED:
                    raise ValueError(
                        f"cannot activate failed manifest {manifest_id!r}; "
                        "build a new index version instead"
                    )
                if current is not IndexManifestStatus.ACTIVE:
                    conn.execute(
                        "UPDATE index_manifests SET status = 'retired', "
                        "retired_at = ? WHERE status = 'active'",
                        (now,),
                    )
                    conn.execute(
                        "UPDATE index_manifests SET status = 'active', "
                        "activated_at = ?, retired_at = NULL, error_message = NULL "
                        "WHERE id = ?",
                        (now, manifest_id),
                    )
            updated = conn.execute(
                "SELECT * FROM index_manifests WHERE id = ?", (manifest_id,)
            ).fetchone()
        return IndexManifestRecord.from_row(updated)

    def mark_failed(self, manifest_id: str, error_message: str) -> IndexManifestRecord:
        if not error_message.strip():
            raise ValueError("error_message must be a non-empty string")
        with self._database.connection() as conn:
            with self._database.transaction(conn):
                row = conn.execute(
                    "SELECT status FROM index_manifests WHERE id = ?",
                    (manifest_id,),
                ).fetchone()
                if row is None:
                    raise LookupError(f"index manifest {manifest_id!r} not found")
                if (
                    IndexManifestStatus(row["status"])
                    is not IndexManifestStatus.BUILDING
                ):
                    raise ValueError(
                        "only a building manifest can be marked failed "
                        f"(manifest {manifest_id!r} is {row['status']!r})"
                    )
                conn.execute(
                    "UPDATE index_manifests SET status = 'failed', "
                    "error_message = ? WHERE id = ?",
                    (error_message.strip(), manifest_id),
                )
            updated = conn.execute(
                "SELECT * FROM index_manifests WHERE id = ?", (manifest_id,)
            ).fetchone()
        return IndexManifestRecord.from_row(updated)


class SettingsRepository:
    """JSON-valued key/value settings (authoritative store per README)."""

    def __init__(self, database: Database) -> None:
        self._database = database

    def set(self, key: str, value: Any) -> Any:
        if not key.strip():
            raise ValueError("settings key must be a non-empty string")
        encoded = json.dumps(value)  # TypeError propagates for non-JSON values
        with self._database.connection() as conn, self._database.transaction(conn):
            conn.execute(
                "INSERT INTO settings (key, value_json, updated_at) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET "
                "value_json = excluded.value_json, "
                "updated_at = excluded.updated_at",
                (key.strip(), encoded, utc_now_iso()),
            )
        return value

    def get(self, key: str, default: Any = None) -> Any:
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT value_json FROM settings WHERE key = ?", (key.strip(),)
            ).fetchone()
        if row is None:
            return default
        return json.loads(row["value_json"])

    def delete(self, key: str) -> bool:
        with self._database.connection() as conn, self._database.transaction(conn):
            cursor = conn.execute("DELETE FROM settings WHERE key = ?", (key.strip(),))
            deleted = cursor.rowcount == 1
        return deleted

    def get_all(self) -> dict[str, Any]:
        with self._database.connection() as conn:
            rows = conn.execute("SELECT key, value_json FROM settings").fetchall()
        return {row["key"]: json.loads(row["value_json"]) for row in rows}

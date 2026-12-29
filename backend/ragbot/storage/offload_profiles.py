"""Offload profile + benchmark-run repository (Phase 7B).

Low-frequency metadata only: profile definitions, verification
states, and bounded benchmark summaries. Retention policy: at most
``MAX_RUNS_PER_PROFILE`` benchmark runs are kept per profile
(oldest pruned transactionally on insert); the profile row carries
the latest bounded summary for cheap diagnostics reads. No paths,
secrets, prompts, or content are ever stored here.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from ragbot.storage.database import Database, utc_now_iso
from ragbot.storage.records import (
    OffloadBenchmarkRunRecord,
    OffloadProfileRecord,
)

__all__ = [
    "MAX_RUNS_PER_PROFILE",
    "OffloadProfileRepository",
    "bounded_reason",
]

#: Documented retention bound for benchmark runs per profile.
MAX_RUNS_PER_PROFILE = 10

_REASON_LIMIT = 200


def bounded_reason(text: str | None) -> str | None:
    """Bound a failure reason for storage/diagnostics (no raw dumps)."""
    if not text:
        return None
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return None
    return cleaned[:_REASON_LIMIT]


class OffloadProfileRepository:
    """SQLite-backed offload profile definitions + benchmark runs."""

    def __init__(self, database: Database) -> None:
        self._database = database

    # -- profiles ---------------------------------------------------------------

    def upsert_profile(
        self,
        *,
        profile_id: str,
        provider: str,
        model: str,
        kind: str,
        options: dict[str, Any],
        num_ctx: int,
        num_predict: int,
        total_layers: int | None,
        requested_gpu_layers: int | None,
        hardware_fingerprint: str,
        runtime_version: str | None,
    ) -> OffloadProfileRecord:
        """Return the profile for this identity, creating it
        ``unverified`` on first sight. Existing state is preserved."""
        existing = self.get_profile(profile_id)
        if existing is not None:
            return existing
        now = utc_now_iso()
        with self._database.connection() as conn, self._database.transaction(conn):
            conn.execute(
                "INSERT INTO offload_profiles (id, provider, model, kind, "
                "options_json, num_ctx, num_predict, total_layers, "
                "requested_gpu_layers, observed_placement_json, state, "
                "failure_reason, hardware_fingerprint, runtime_version, "
                "benchmark_summary_json, last_benchmark_at, created_at, "
                "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, "
                "'unverified', NULL, ?, ?, NULL, NULL, ?, ?)",
                (
                    profile_id,
                    provider,
                    model,
                    kind,
                    json.dumps(options, sort_keys=True),
                    num_ctx,
                    num_predict,
                    total_layers,
                    requested_gpu_layers,
                    hardware_fingerprint,
                    runtime_version,
                    now,
                    now,
                ),
            )
        created = self.get_profile(profile_id)
        assert created is not None  # inserted just above
        return created

    def get_profile(self, profile_id: str) -> OffloadProfileRecord | None:
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT * FROM offload_profiles WHERE id = ?", (profile_id,)
            ).fetchone()
        return OffloadProfileRecord.from_row(row) if row is not None else None

    def list_profiles(self) -> list[OffloadProfileRecord]:
        with self._database.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM offload_profiles ORDER BY created_at, id"
            ).fetchall()
        return [OffloadProfileRecord.from_row(row) for row in rows]

    def count_verified_compatible(self, hardware_fingerprint: str) -> int:
        """Verified profiles whose fingerprint matches the current one."""
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM offload_profiles WHERE state = 'verified' "
                "AND hardware_fingerprint = ?",
                (hardware_fingerprint,),
            ).fetchone()
        return int(row[0]) if row is not None else 0

    def update_state(
        self,
        profile_id: str,
        state: str,
        *,
        failure_reason: str | None = None,
        observed_placement: dict[str, Any] | None = None,
    ) -> OffloadProfileRecord | None:
        """Transition verification state (bounded reason/observation)."""
        with self._database.connection() as conn, self._database.transaction(conn):
            cursor = conn.execute(
                "UPDATE offload_profiles SET state = ?, failure_reason = ?, "
                "observed_placement_json = COALESCE(?, observed_placement_json), "
                "updated_at = ? WHERE id = ?",
                (
                    state,
                    bounded_reason(failure_reason),
                    json.dumps(observed_placement, sort_keys=True)
                    if observed_placement is not None
                    else None,
                    utc_now_iso(),
                    profile_id,
                ),
            )
            updated = cursor.rowcount > 0
        return self.get_profile(profile_id) if updated else None

    # -- benchmark runs ----------------------------------------------------------

    def record_benchmark(
        self,
        *,
        profile_id: str,
        outcome: str,
        failure_reason: str | None,
        warmup_count: int,
        measured_count: int,
        ttft_ms: float | None,
        total_ms: float | None,
        provider_load_duration_ms: float | None,
        provider_prompt_eval_count: int | None,
        provider_prompt_eval_duration_ms: float | None,
        provider_eval_count: int | None,
        provider_eval_duration_ms: float | None,
        provider_tokens_per_second: float | None,
        memory_before_bytes: int | None,
        memory_after_bytes: int | None,
        new_state: str,
        benchmark_summary: dict[str, Any],
    ) -> OffloadBenchmarkRunRecord:
        """Persist one run, prune to the retention bound, and update
        the profile's state/summary — all in one transaction."""
        run_id = f"run-{uuid.uuid4().hex[:16]}"
        now = utc_now_iso()
        with self._database.connection() as conn, self._database.transaction(conn):
            conn.execute(
                "INSERT INTO offload_benchmark_runs (id, profile_id, "
                "recorded_at, outcome, failure_reason, warmup_count, "
                "measured_count, ttft_ms, total_ms, provider_load_duration_ms, "
                "provider_prompt_eval_count, provider_prompt_eval_duration_ms, "
                "provider_eval_count, provider_eval_duration_ms, "
                "provider_tokens_per_second, memory_before_bytes, "
                "memory_after_bytes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                "?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    profile_id,
                    now,
                    outcome,
                    bounded_reason(failure_reason),
                    warmup_count,
                    measured_count,
                    ttft_ms,
                    total_ms,
                    provider_load_duration_ms,
                    provider_prompt_eval_count,
                    provider_prompt_eval_duration_ms,
                    provider_eval_count,
                    provider_eval_duration_ms,
                    provider_tokens_per_second,
                    memory_before_bytes,
                    memory_after_bytes,
                ),
            )
            conn.execute(
                "DELETE FROM offload_benchmark_runs WHERE profile_id = ? AND "
                "id NOT IN (SELECT id FROM offload_benchmark_runs "
                "WHERE profile_id = ? ORDER BY recorded_at DESC, id DESC "
                "LIMIT ?)",
                (profile_id, profile_id, MAX_RUNS_PER_PROFILE),
            )
            conn.execute(
                "UPDATE offload_profiles SET state = ?, failure_reason = ?, "
                "benchmark_summary_json = ?, last_benchmark_at = ?, "
                "updated_at = ? WHERE id = ?",
                (
                    new_state,
                    bounded_reason(failure_reason),
                    json.dumps(benchmark_summary, sort_keys=True),
                    now,
                    now,
                    profile_id,
                ),
            )
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT * FROM offload_benchmark_runs WHERE id = ?", (run_id,)
            ).fetchone()
        assert row is not None
        return OffloadBenchmarkRunRecord.from_row(row)

    def list_runs(
        self, profile_id: str, *, limit: int = MAX_RUNS_PER_PROFILE
    ) -> list[OffloadBenchmarkRunRecord]:
        with self._database.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM offload_benchmark_runs WHERE profile_id = ? "
                "ORDER BY recorded_at DESC, id DESC LIMIT ?",
                (profile_id, limit),
            ).fetchall()
        return [OffloadBenchmarkRunRecord.from_row(row) for row in rows]

    def latest_run(self, profile_id: str) -> OffloadBenchmarkRunRecord | None:
        runs = self.list_runs(profile_id, limit=1)
        return runs[0] if runs else None

"""Typed records mirroring SQLite rows.

Repositories return these instead of ``sqlite3.Row`` so callers (future
API/services) never depend on SQL result shapes. JSON columns
(``authors_json``, ``metadata_json``) are decoded here, once.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from ragbot.documents import DocumentOrigin
from ragbot.storage.states import (
    DocumentStatus,
    GenerationRequestStatus,
    IngestionJobStatus,
)

__all__ = [
    "ChatRecord",
    "ChunkRecord",
    "CitationRecord",
    "DocumentRecord",
    "GenerationRequestRecord",
    "IndexManifestRecord",
    "IndexManifestStatus",
    "IngestionJobRecord",
    "MessageRecord",
    "PaperMetadataRecord",
    "ParentSectionRecord",
]


class IndexManifestStatus(StrEnum):
    BUILDING = "building"
    ACTIVE = "active"
    RETIRED = "retired"
    FAILED = "failed"


def _loads_object(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, dict) else {}


def _loads_str_list(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        return ()
    return tuple(str(item) for item in parsed)


@dataclass(frozen=True)
class DocumentRecord:
    id: str
    collection_id: str
    original_filename: str
    content_hash: str
    storage_path: str | None
    origin: DocumentOrigin
    status: DocumentStatus
    parser_version: str | None
    chunker_version: str | None
    embedding_model: str | None
    index_version: str | None
    page_count: int | None
    error_message: str | None
    created_at: str
    updated_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> DocumentRecord:
        return cls(
            id=row["id"],
            collection_id=row["collection_id"],
            original_filename=row["original_filename"],
            content_hash=row["content_hash"],
            storage_path=row["storage_path"],
            origin=DocumentOrigin(row["origin"]),
            status=DocumentStatus(row["status"]),
            parser_version=row["parser_version"],
            chunker_version=row["chunker_version"],
            embedding_model=row["embedding_model"],
            index_version=row["index_version"],
            page_count=row["page_count"],
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


@dataclass(frozen=True)
class PaperMetadataRecord:
    document_id: str
    title: str | None
    authors: tuple[str, ...]
    year: int | None
    doi: str | None
    venue: str | None
    abstract: str | None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> PaperMetadataRecord:
        return cls(
            document_id=row["document_id"],
            title=row["title"],
            authors=_loads_str_list(row["authors_json"]),
            year=row["year"],
            doi=row["doi"],
            venue=row["venue"],
            abstract=row["abstract"],
            metadata=_loads_object(row["metadata_json"]),
        )


@dataclass(frozen=True)
class ParentSectionRecord:
    id: str
    document_id: str
    ordinal: int
    section_title: str | None
    page_start: int | None
    page_end: int | None
    text: str
    created_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> ParentSectionRecord:
        return cls(
            id=row["id"],
            document_id=row["document_id"],
            ordinal=row["ordinal"],
            section_title=row["section_title"],
            page_start=row["page_start"],
            page_end=row["page_end"],
            text=row["text"],
            created_at=row["created_at"],
        )


@dataclass(frozen=True)
class ChunkRecord:
    id: str
    document_id: str
    parent_id: str | None
    collection_id: str
    ordinal: int
    text: str
    original_filename: str
    content_hash: str
    section_title: str | None
    page_start: int | None
    page_end: int | None
    parser_version: str
    chunker_version: str
    embedding_model: str | None
    index_version: str | None
    origin: DocumentOrigin
    bbox_x0: float | None
    bbox_y0: float | None
    bbox_x1: float | None
    bbox_y1: float | None
    created_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> ChunkRecord:
        return cls(
            id=row["id"],
            document_id=row["document_id"],
            parent_id=row["parent_id"],
            collection_id=row["collection_id"],
            ordinal=row["ordinal"],
            text=row["text"],
            original_filename=row["original_filename"],
            content_hash=row["content_hash"],
            section_title=row["section_title"],
            page_start=row["page_start"],
            page_end=row["page_end"],
            parser_version=row["parser_version"],
            chunker_version=row["chunker_version"],
            embedding_model=row["embedding_model"],
            index_version=row["index_version"],
            origin=DocumentOrigin(row["origin"]),
            bbox_x0=row["bbox_x0"],
            bbox_y0=row["bbox_y0"],
            bbox_x1=row["bbox_x1"],
            bbox_y1=row["bbox_y1"],
            created_at=row["created_at"],
        )

    @property
    def bbox(self) -> tuple[float, float, float, float] | None:
        if None in (self.bbox_x0, self.bbox_y0, self.bbox_x1, self.bbox_y1):
            return None
        return (self.bbox_x0, self.bbox_y0, self.bbox_x1, self.bbox_y1)  # type: ignore[return-value]


@dataclass(frozen=True)
class IngestionJobRecord:
    id: str
    document_id: str | None
    kind: str
    status: IngestionJobStatus
    attempts: int
    error_message: str | None
    metadata: dict[str, Any]
    started_at: str | None
    finished_at: str | None
    leased_by: str | None
    lease_expires_at: str | None
    heartbeat_at: str | None
    created_at: str
    updated_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> IngestionJobRecord:
        return cls(
            id=row["id"],
            document_id=row["document_id"],
            kind=row["kind"],
            status=IngestionJobStatus(row["status"]),
            attempts=row["attempts"],
            error_message=row["error_message"],
            metadata=_loads_object(row["metadata_json"]),
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            leased_by=row["leased_by"],
            lease_expires_at=row["lease_expires_at"],
            heartbeat_at=row["heartbeat_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


@dataclass(frozen=True)
class ChatRecord:
    id: str
    title: str | None
    created_at: str
    updated_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> ChatRecord:
        return cls(
            id=row["id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


@dataclass(frozen=True)
class MessageRecord:
    id: str
    chat_id: str
    ordinal: int
    role: str
    content: str
    model: str | None
    error_message: str | None
    created_at: str
    # Phase 4B terminal answer state for assistant messages
    # (completed/cancelled/failed); NULL for user/system/legacy rows.
    status: str | None = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> MessageRecord:
        keys = row.keys()
        return cls(
            id=row["id"],
            chat_id=row["chat_id"],
            ordinal=row["ordinal"],
            role=row["role"],
            content=row["content"],
            model=row["model"],
            error_message=row["error_message"],
            created_at=row["created_at"],
            status=row["status"] if "status" in keys else None,
        )


@dataclass(frozen=True)
class CitationRecord:
    message_id: str
    chunk_id: str
    evidence_id: str
    page_start: int | None
    page_end: int | None
    created_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> CitationRecord:
        return cls(
            message_id=row["message_id"],
            chunk_id=row["chunk_id"],
            evidence_id=row["evidence_id"],
            page_start=row["page_start"],
            page_end=row["page_end"],
            created_at=row["created_at"],
        )


@dataclass(frozen=True)
class IndexManifestRecord:
    id: str
    index_version: str
    embedding_model: str
    vector_dimension: int | None
    collection_name: str
    status: IndexManifestStatus
    document_count: int
    vector_count: int
    error_message: str | None
    metadata: dict[str, Any]
    created_at: str
    activated_at: str | None
    retired_at: str | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> IndexManifestRecord:
        return cls(
            id=row["id"],
            index_version=row["index_version"],
            embedding_model=row["embedding_model"],
            vector_dimension=row["vector_dimension"],
            collection_name=row["collection_name"],
            status=IndexManifestStatus(row["status"]),
            document_count=row["document_count"],
            vector_count=row["vector_count"],
            error_message=row["error_message"],
            metadata=_loads_object(row["metadata_json"]),
            created_at=row["created_at"],
            activated_at=row["activated_at"],
            retired_at=row["retired_at"],
        )


def _loads_list(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(str(item) for item in parsed)


def _loads_optional_list(raw: str | None) -> tuple[str, ...] | None:
    if raw is None:
        return None
    return _loads_list(raw)


@dataclass(frozen=True)
class RuntimeLeaseRecord:
    """One transient interactive-activity lease row (Phase 7A)."""

    id: str
    request_id: str
    owner: str
    acquired_at: str
    heartbeat_at: str
    expires_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> RuntimeLeaseRecord:
        return cls(
            id=row["id"],
            request_id=row["request_id"],
            owner=row["owner"],
            acquired_at=row["acquired_at"],
            heartbeat_at=row["heartbeat_at"],
            expires_at=row["expires_at"],
        )


@dataclass(frozen=True)
class GenerationRequestRecord:
    """One durable generation request (Phase 4B idempotency/recovery)."""

    id: str
    chat_id: str
    client_request_id: str
    user_message_id: str | None
    assistant_message_id: str | None
    query: str
    document_ids: tuple[str, ...] | None
    origin: str | None
    evidence_limit: int | None
    status: GenerationRequestStatus
    model: str | None
    error_message: str | None
    warnings: tuple[str, ...]
    created_at: str
    finished_at: str | None
    # Phase 6B multi-paper fields (defaults keep pre-6B rows usable).
    mode: str = "single_paper"
    matrix_hash: str | None = None
    subquestions: tuple[str, ...] = ()
    rounds_used: int | None = None
    coverage: dict[str, Any] | None = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> GenerationRequestRecord:
        return cls(
            id=row["id"],
            chat_id=row["chat_id"],
            client_request_id=row["client_request_id"],
            user_message_id=row["user_message_id"],
            assistant_message_id=row["assistant_message_id"],
            query=row["query"],
            document_ids=_loads_optional_list(row["document_ids_json"]),
            origin=row["origin"],
            evidence_limit=row["evidence_limit"],
            status=GenerationRequestStatus(row["status"]),
            model=row["model"],
            error_message=row["error_message"],
            warnings=_loads_list(row["warnings_json"]),
            created_at=row["created_at"],
            finished_at=row["finished_at"],
            mode=row["mode"] or "single_paper",
            matrix_hash=row["matrix_hash"],
            subquestions=tuple(_loads_list(row["subquestions_json"])),
            rounds_used=row["rounds_used"],
            coverage=(
                json.loads(row["coverage_json"]) if row["coverage_json"] else None
            ),
        )


# ---------------------------------------------------------------------------
# Phase 7B offload profiles + benchmark runs (low-frequency metadata)
# ---------------------------------------------------------------------------

PROFILE_STATES = ("unverified", "verified", "not_beneficial", "rejected", "stale")
PROFILE_KINDS = (
    "provider_default",
    "cpu_requested",
    "provider_managed_gpu",
    "explicit_gpu_layers",
)
BENCHMARK_OUTCOMES = ("verified", "not_beneficial", "rejected", "stale")


@dataclass(frozen=True)
class OffloadProfileRecord:
    """One offload profile definition + verification state (Phase 7B).

    ``options`` are the allowlisted *requested* generation options;
    ``observed_placement`` is separately recorded observed behavior
    (JSON object) or ``None`` (unknown). A requested option is never
    promoted into observed placement.
    """

    id: str
    provider: str
    model: str
    kind: str
    options: dict[str, Any]
    num_ctx: int
    num_predict: int
    total_layers: int | None
    requested_gpu_layers: int | None
    observed_placement: dict[str, Any] | None
    state: str
    failure_reason: str | None
    hardware_fingerprint: str
    runtime_version: str | None
    benchmark_summary: dict[str, Any] | None
    last_benchmark_at: str | None
    created_at: str
    updated_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> OffloadProfileRecord:
        return cls(
            id=row["id"],
            provider=row["provider"],
            model=row["model"],
            kind=row["kind"],
            options=_loads_object(row["options_json"]),
            num_ctx=row["num_ctx"],
            num_predict=row["num_predict"],
            total_layers=row["total_layers"],
            requested_gpu_layers=row["requested_gpu_layers"],
            observed_placement=(
                _loads_object(row["observed_placement_json"])
                if row["observed_placement_json"]
                else None
            ),
            state=row["state"],
            failure_reason=row["failure_reason"],
            hardware_fingerprint=row["hardware_fingerprint"],
            runtime_version=row["runtime_version"],
            benchmark_summary=(
                _loads_object(row["benchmark_summary_json"])
                if row["benchmark_summary_json"]
                else None
            ),
            last_benchmark_at=row["last_benchmark_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


@dataclass(frozen=True)
class OffloadBenchmarkRunRecord:
    """One bounded benchmark execution record (Phase 7B).

    Timing fields are ``None`` when the provider did not supply
    trustworthy metadata — never fabricated. ``provider_tokens_
    per_second`` exists only when computed from provider-supplied
    eval count/duration.
    """

    id: str
    profile_id: str
    recorded_at: str
    outcome: str
    failure_reason: str | None
    warmup_count: int
    measured_count: int
    ttft_ms: float | None
    total_ms: float | None
    provider_load_duration_ms: float | None
    provider_prompt_eval_count: int | None
    provider_prompt_eval_duration_ms: float | None
    provider_eval_count: int | None
    provider_eval_duration_ms: float | None
    provider_tokens_per_second: float | None
    memory_before_bytes: int | None
    memory_after_bytes: int | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> OffloadBenchmarkRunRecord:
        return cls(
            id=row["id"],
            profile_id=row["profile_id"],
            recorded_at=row["recorded_at"],
            outcome=row["outcome"],
            failure_reason=row["failure_reason"],
            warmup_count=row["warmup_count"],
            measured_count=row["measured_count"],
            ttft_ms=row["ttft_ms"],
            total_ms=row["total_ms"],
            provider_load_duration_ms=row["provider_load_duration_ms"],
            provider_prompt_eval_count=row["provider_prompt_eval_count"],
            provider_prompt_eval_duration_ms=row["provider_prompt_eval_duration_ms"],
            provider_eval_count=row["provider_eval_count"],
            provider_eval_duration_ms=row["provider_eval_duration_ms"],
            provider_tokens_per_second=row["provider_tokens_per_second"],
            memory_before_bytes=row["memory_before_bytes"],
            memory_after_bytes=row["memory_after_bytes"],
        )

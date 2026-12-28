"""Document and ingestion-job state machines.

Document states follow the README ingestion pipeline
(``queued → parsing → chunking → embedding → indexing → ready``, with
``failed`` reachable from any active state). Job states mirror the
document pipeline plus terminal ``succeeded``/``cancelled`` outcomes.

Rules encoded here (and only here):

* transitions are forward-only along the pipeline, except explicit
  retry edges ``failed → queued`` / ``cancelled → queued`` and the
  document reindex edge ``ready → queued``;
* a document can never jump straight to ``ready`` — in particular not
  merely because its database row exists (repositories also enforce
  that new documents start as ``queued``);
* ``succeeded`` (jobs) is terminal.

Repositories validate through these helpers before issuing any UPDATE,
so the rules are unit-testable without a database.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TypeVar

__all__ = [
    "DOCUMENT_TRANSITIONS",
    "JOB_TRANSITIONS",
    "DocumentStatus",
    "IngestionJobStatus",
    "InvalidStateTransition",
    "validate_document_transition",
    "validate_job_transition",
]


class InvalidStateTransition(ValueError):
    """Raised when a requested state transition is not an allowed edge."""


class DocumentStatus(StrEnum):
    QUEUED = "queued"
    PARSING = "parsing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    READY = "ready"
    FAILED = "failed"


class IngestionJobStatus(StrEnum):
    QUEUED = "queued"
    PARSING = "parsing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


DOCUMENT_TRANSITIONS: dict[DocumentStatus, frozenset[DocumentStatus]] = {
    DocumentStatus.QUEUED: frozenset({DocumentStatus.PARSING, DocumentStatus.FAILED}),
    DocumentStatus.PARSING: frozenset({DocumentStatus.CHUNKING, DocumentStatus.FAILED}),
    DocumentStatus.CHUNKING: frozenset(
        {DocumentStatus.EMBEDDING, DocumentStatus.FAILED}
    ),
    DocumentStatus.EMBEDDING: frozenset(
        {DocumentStatus.INDEXING, DocumentStatus.FAILED}
    ),
    DocumentStatus.INDEXING: frozenset({DocumentStatus.READY, DocumentStatus.FAILED}),
    # ``ready → queued`` is the explicit reindex/re-ingest entry edge;
    # it does not skip the pipeline on the way back to ready.
    DocumentStatus.READY: frozenset({DocumentStatus.QUEUED}),
    DocumentStatus.FAILED: frozenset({DocumentStatus.QUEUED}),
}

JOB_TRANSITIONS: dict[IngestionJobStatus, frozenset[IngestionJobStatus]] = {
    IngestionJobStatus.QUEUED: frozenset(
        {
            IngestionJobStatus.PARSING,
            IngestionJobStatus.FAILED,
            IngestionJobStatus.CANCELLED,
        }
    ),
    IngestionJobStatus.PARSING: frozenset(
        {
            IngestionJobStatus.CHUNKING,
            IngestionJobStatus.FAILED,
            IngestionJobStatus.CANCELLED,
        }
    ),
    IngestionJobStatus.CHUNKING: frozenset(
        {
            IngestionJobStatus.EMBEDDING,
            IngestionJobStatus.FAILED,
            IngestionJobStatus.CANCELLED,
        }
    ),
    IngestionJobStatus.EMBEDDING: frozenset(
        {
            IngestionJobStatus.INDEXING,
            IngestionJobStatus.FAILED,
            IngestionJobStatus.CANCELLED,
        }
    ),
    IngestionJobStatus.INDEXING: frozenset(
        {
            IngestionJobStatus.SUCCEEDED,
            IngestionJobStatus.FAILED,
            IngestionJobStatus.CANCELLED,
        }
    ),
    IngestionJobStatus.SUCCEEDED: frozenset(),
    IngestionJobStatus.FAILED: frozenset({IngestionJobStatus.QUEUED}),
    IngestionJobStatus.CANCELLED: frozenset({IngestionJobStatus.QUEUED}),
}


StatusT = TypeVar("StatusT", bound=StrEnum)


def _validate(
    kind: str,
    transitions: dict[StatusT, frozenset[StatusT]],
    current: StatusT,
    target: StatusT,
) -> None:
    allowed = transitions.get(current, frozenset())
    if target not in allowed:
        allowed_text = (
            ", ".join(sorted(str(item) for item in allowed)) or "none (terminal)"
        )
        raise InvalidStateTransition(
            f"invalid {kind} transition {current!r} -> {target!r}; "
            f"allowed next states: {allowed_text}"
        )


def validate_document_transition(
    current: DocumentStatus, target: DocumentStatus
) -> None:
    """Raise :class:`InvalidStateTransition` unless the edge is allowed."""
    _validate("document", DOCUMENT_TRANSITIONS, current, target)


def validate_job_transition(
    current: IngestionJobStatus, target: IngestionJobStatus
) -> None:
    """Raise :class:`InvalidStateTransition` unless the edge is allowed."""
    _validate("ingestion job", JOB_TRANSITIONS, current, target)

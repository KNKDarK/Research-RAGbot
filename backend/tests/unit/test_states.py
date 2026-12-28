"""State-machine unit tests (no database involved)."""

from __future__ import annotations

import pytest

from ragbot.storage.states import (
    DocumentStatus,
    IngestionJobStatus,
    InvalidStateTransition,
    validate_document_transition,
    validate_job_transition,
)


@pytest.mark.parametrize(
    ("current", "target"),
    [
        (DocumentStatus.QUEUED, DocumentStatus.PARSING),
        (DocumentStatus.PARSING, DocumentStatus.CHUNKING),
        (DocumentStatus.CHUNKING, DocumentStatus.AWAITING_INDEXING),
        (DocumentStatus.AWAITING_INDEXING, DocumentStatus.EMBEDDING),
        (DocumentStatus.EMBEDDING, DocumentStatus.INDEXING),
        (DocumentStatus.INDEXING, DocumentStatus.READY),
        (DocumentStatus.PARSING, DocumentStatus.FAILED),
        (DocumentStatus.FAILED, DocumentStatus.QUEUED),
        (DocumentStatus.READY, DocumentStatus.QUEUED),  # explicit reindex edge
    ],
)
def test_valid_document_transitions(
    current: DocumentStatus, target: DocumentStatus
) -> None:
    validate_document_transition(current, target)  # must not raise


@pytest.mark.parametrize(
    ("current", "target"),
    [
        (DocumentStatus.QUEUED, DocumentStatus.READY),  # row exists != ready
        (DocumentStatus.QUEUED, DocumentStatus.CHUNKING),  # cannot skip parsing
        (DocumentStatus.AWAITING_INDEXING, DocumentStatus.READY),  # not indexed yet
        (DocumentStatus.CHUNKING, DocumentStatus.EMBEDDING),  # must park first
        (DocumentStatus.PARSING, DocumentStatus.READY),
        (DocumentStatus.READY, DocumentStatus.PARSING),
        (DocumentStatus.READY, DocumentStatus.FAILED),
        (DocumentStatus.FAILED, DocumentStatus.PARSING),
        (DocumentStatus.QUEUED, DocumentStatus.QUEUED),  # no self-loop
    ],
)
def test_invalid_document_transitions(
    current: DocumentStatus, target: DocumentStatus
) -> None:
    with pytest.raises(InvalidStateTransition):
        validate_document_transition(current, target)


@pytest.mark.parametrize(
    ("current", "target"),
    [
        (IngestionJobStatus.QUEUED, IngestionJobStatus.PARSING),
        (IngestionJobStatus.CHUNKING, IngestionJobStatus.AWAITING_INDEXING),
        (IngestionJobStatus.AWAITING_INDEXING, IngestionJobStatus.EMBEDDING),
        (IngestionJobStatus.INDEXING, IngestionJobStatus.SUCCEEDED),
        (IngestionJobStatus.CHUNKING, IngestionJobStatus.FAILED),
        (IngestionJobStatus.PARSING, IngestionJobStatus.CANCELLED),
        (IngestionJobStatus.FAILED, IngestionJobStatus.QUEUED),
        (IngestionJobStatus.CANCELLED, IngestionJobStatus.QUEUED),
    ],
)
def test_valid_job_transitions(
    current: IngestionJobStatus, target: IngestionJobStatus
) -> None:
    validate_job_transition(current, target)


@pytest.mark.parametrize(
    ("current", "target"),
    [
        (IngestionJobStatus.QUEUED, IngestionJobStatus.SUCCEEDED),
        (IngestionJobStatus.SUCCEEDED, IngestionJobStatus.QUEUED),  # terminal
        (IngestionJobStatus.SUCCEEDED, IngestionJobStatus.FAILED),
        (IngestionJobStatus.FAILED, IngestionJobStatus.PARSING),
        (IngestionJobStatus.CANCELLED, IngestionJobStatus.SUCCEEDED),
    ],
)
def test_invalid_job_transitions(
    current: IngestionJobStatus, target: IngestionJobStatus
) -> None:
    with pytest.raises(InvalidStateTransition):
        validate_job_transition(current, target)

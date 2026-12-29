"""Grounded answer generation (Phase 4B).

Connects the Phase 4A retrieval service to the configured embedded
generation model: prompt construction, streamed generation, backend
citation validation, honest persistence. No reranking, query
rewriting, or multi-paper planning happens here.
"""

from ragbot.generation.citations import (
    CitationResolution,
    ResolvedCitation,
    parse_citation_labels,
    validate_citations,
)
from ragbot.generation.prompt import (
    INSUFFICIENT_EVIDENCE,
    BuiltPrompt,
    build_prompt,
)
from ragbot.generation.service import (
    ChatNotFound,
    ClientRequestConflict,
    GenerationBusy,
    GenerationError,
    GenerationNotConfigured,
    GenerationService,
    PreparedGeneration,
    ReplayPrepared,
    RequestInProgress,
    StreamCancelled,
    StreamDone,
    StreamError,
    StreamEvent,
    StreamEvidence,
    StreamStatus,
    StreamToken,
)

__all__ = [
    "INSUFFICIENT_EVIDENCE",
    "BuiltPrompt",
    "ChatNotFound",
    "CitationResolution",
    "ClientRequestConflict",
    "GenerationBusy",
    "GenerationError",
    "GenerationNotConfigured",
    "GenerationService",
    "PreparedGeneration",
    "ReplayPrepared",
    "RequestInProgress",
    "ResolvedCitation",
    "StreamCancelled",
    "StreamDone",
    "StreamError",
    "StreamEvent",
    "StreamEvidence",
    "StreamStatus",
    "StreamToken",
    "build_prompt",
    "parse_citation_labels",
    "validate_citations",
]

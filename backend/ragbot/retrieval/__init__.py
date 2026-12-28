"""Hybrid retrieval (Phase 4A): dense + lexical candidates fused with RRF,
revalidated against SQLite, and built into bounded parent-aware evidence.
No generation happens here — that is a later phase.
"""

from ragbot.retrieval.evidence import (
    PREVIEW_TOKENIZER_STRATEGY,
    CandidateInput,
    EvidenceBundle,
    EvidenceItem,
    build_evidence,
)
from ragbot.retrieval.service import (
    RetrievalDiagnostics,
    RetrievalIndexUnavailable,
    RetrievalRebuildRequired,
    RetrievalResult,
    RetrievalService,
    build_fts_match_query,
)

__all__ = [
    "PREVIEW_TOKENIZER_STRATEGY",
    "CandidateInput",
    "EvidenceBundle",
    "EvidenceItem",
    "RetrievalDiagnostics",
    "RetrievalIndexUnavailable",
    "RetrievalRebuildRequired",
    "RetrievalResult",
    "RetrievalService",
    "build_evidence",
    "build_fts_match_query",
]

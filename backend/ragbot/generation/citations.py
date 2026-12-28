"""Backend-owned citation validation (Phase 4B).

The model proposes citations as ``[E1]``-style labels; the backend —
never the model — resolves them. Only exact ``[E<digits>]`` matches
against the evidence set supplied for *this* answer become valid
citations. Repeated labels deduplicate in first-appearance order.
Unknown or out-of-scope labels are reported as invalid (bounded by
the caller) and never silently replaced with a different source.

Citation-ID validation proves only that a label was supplied with
this answer and maps to that chunk — it does **not** prove the cited
text semantically supports the claim. Invalid label text remains in
the raw answer text (we do not rewrite model output); it is simply
not presented as a validated citation or source link.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ragbot.retrieval.evidence import EvidenceItem

__all__ = [
    "CitationResolution",
    "ResolvedCitation",
    "parse_citation_labels",
    "validate_citations",
]

_CITATION_RE = re.compile(r"\[E(\d+)\]")


@dataclass(frozen=True)
class ResolvedCitation:
    """A validated label resolved to backend-owned source metadata."""

    label: str
    chunk_id: str
    document_id: str
    parent_id: str | None
    filename: str
    title: str | None
    origin: str
    section_title: str | None
    page_start: int | None
    page_end: int | None


@dataclass(frozen=True)
class CitationResolution:
    valid: tuple[ResolvedCitation, ...]
    invalid_labels: tuple[str, ...]


def parse_citation_labels(text: str) -> list[str]:
    """Return every ``[E<n>]`` label in order of appearance (with repeats)."""
    return [f"E{match.group(1)}" for match in _CITATION_RE.finditer(text)]


def validate_citations(
    text: str, evidence: Sequence[EvidenceItem]
) -> CitationResolution:
    """Resolve ``text``'s citation labels against this answer's evidence."""
    by_label = {item.label: item for item in evidence}
    valid: list[ResolvedCitation] = []
    seen_valid: set[str] = set()
    invalid: list[str] = []
    seen_invalid: set[str] = set()
    for label in parse_citation_labels(text):
        item = by_label.get(label)
        if item is None:
            if label not in seen_invalid:
                seen_invalid.add(label)
                invalid.append(label)
            continue
        if label in seen_valid:
            continue
        seen_valid.add(label)
        valid.append(
            ResolvedCitation(
                label=label,
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                parent_id=item.parent_id,
                filename=item.filename,
                title=item.title,
                origin=item.origin.value,
                section_title=item.section_title,
                page_start=item.page_start,
                page_end=item.page_end,
            )
        )
    return CitationResolution(valid=tuple(valid), invalid_labels=tuple(invalid))

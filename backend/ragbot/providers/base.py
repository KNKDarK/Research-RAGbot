"""Provider interfaces for the target backend.

Services in later phases depend on these protocols, never on a concrete
provider (llama.cpp sidecar, local embedding runtime, reranker
runtime, ...), so swapping or
faking a provider in tests does not touch application logic.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Produces one embedding vector per input text, in order."""

    def embed(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> list[list[float]]:
        """Embed ``texts``; every vector must share the same dimension.

        ``batch_size`` optionally bounds per-request batches without
        changing result ordering. Providers that participate in
        versioned indexing also declare ``provider_name``,
        ``input_serialization``, and ``normalization`` attributes so
        incompatible behaviour cannot share an index fingerprint.
        """


@dataclass(frozen=True)
class GenerationChunk:
    """One streamed generation fragment.

    ``text`` is an exact provider fragment (never padded with added
    whitespace). The chunk with ``done=True`` is the terminal record;
    ``info`` carries provider-reported metadata from that record
    (durations/counts) when the provider supplied it — values are
    passed through, never fabricated. Reasoning/thinking fields, if a
    provider emits them, are NOT part of ``text``.
    """

    text: str
    done: bool = False
    info: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class RerankerProvider(Protocol):
    """Scores (query, text) pairs for reranking; higher is better.

    Implementations must return exactly one finite float per input
    text, in input order. Availability checks must be cheap and
    side-effect free (no model downloads). Failures raise the
    implementation's reranker errors; callers fall back gracefully.
    """

    def is_available(self) -> bool: ...

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


@runtime_checkable
class GenerationProvider(Protocol):
    """Produces a single completion for a prompt (non-streaming)."""

    def generate(self, prompt: str) -> str:
        """Return the model's completion for ``prompt``."""
        ...

    def generate_stream(self, prompt: str) -> Iterator[GenerationChunk]:
        """Yield completion fragments in order; last chunk has done=True.

        Closing the returned iterator early must release the
        underlying provider response (cancellation contract).
        """
        ...


@runtime_checkable
class ModelCatalogProvider(Protocol):
    """Reports which models are actually installed in the local runtime."""

    def list_models(self) -> list[str]:
        """Return exact model tags available locally, in runtime order."""
        ...

    def is_model_available(self, model: str) -> bool:
        """Return True only on an exact tag match (never a prefix match)."""
        ...

"""Provider interfaces for the target backend.

Services in later phases depend on these protocols, never on a concrete
provider (Ollama, llama.cpp, a reranker runtime, ...), so swapping or
faking a provider in tests does not touch application logic.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable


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


@runtime_checkable
class GenerationProvider(Protocol):
    """Produces a single completion for a prompt (non-streaming)."""

    def generate(self, prompt: str) -> str:
        """Return the model's completion for ``prompt``."""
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

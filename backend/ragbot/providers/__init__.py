"""Inference/index provider interfaces and implementations."""

from ragbot.providers.base import (
    EmbeddingProvider,
    GenerationProvider,
    ModelCatalogProvider,
)
from ragbot.providers.ollama import (
    OllamaClient,
    OllamaError,
    OllamaUnavailable,
    invoke_with_retry,
)

__all__ = [
    "EmbeddingProvider",
    "GenerationProvider",
    "ModelCatalogProvider",
    "OllamaClient",
    "OllamaError",
    "OllamaUnavailable",
    "invoke_with_retry",
]

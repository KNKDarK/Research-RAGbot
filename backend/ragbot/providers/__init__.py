"""Inference/index provider interfaces and implementations."""

from ragbot.providers.base import (
    EmbeddingProvider,
    GenerationChunk,
    GenerationProvider,
    ModelCatalogProvider,
)
from ragbot.providers.embedding import (
    EmbeddingArtifactBlocked,
    EmbeddingProviderError,
    EmbeddingRuntimeUnavailable,
    LocalEmbeddingProvider,
)
from ragbot.providers.llama_cpp import (
    ContextBudgetExceeded,
    LlamaCppError,
    LlamaCppGenerationProvider,
    LlamaCppUnavailable,
)
from ragbot.providers.qdrant import (
    CollectionInfo,
    QdrantError,
    QdrantUnavailable,
    QdrantVectorIndex,
    ScoredPoint,
    VectorIndexProvider,
    VectorPoint,
)

__all__ = [
    "CollectionInfo",
    "ContextBudgetExceeded",
    "EmbeddingArtifactBlocked",
    "EmbeddingProvider",
    "EmbeddingProviderError",
    "EmbeddingRuntimeUnavailable",
    "GenerationChunk",
    "GenerationProvider",
    "LlamaCppError",
    "LlamaCppGenerationProvider",
    "LlamaCppUnavailable",
    "LocalEmbeddingProvider",
    "ModelCatalogProvider",
    "QdrantError",
    "QdrantUnavailable",
    "QdrantVectorIndex",
    "ScoredPoint",
    "VectorIndexProvider",
    "VectorPoint",
]

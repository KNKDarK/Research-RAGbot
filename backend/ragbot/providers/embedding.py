"""Separate genuinely-local embedding provider (migration §5).

Loads only hash-validated artifacts from the app-managed bundle via
an offline, ``local_files_only`` / ``trust_remote_code=False``
encoder (sentence-transformers when installed). Initialization never
downloads anything. Embeddings are never derived from the generation
GGUF. Artifact failures (``EMBEDDING_ARTIFACT_BLOCKED``) surface
distinctly from runtime and Qdrant failures, and the provider
declares the fingerprint components that version every index it
produces — existing Ollama-derived indexes can never match.
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ragbot.config import Settings
from ragbot.runtime.bundle import (
    EMBEDDING_BLOCKED,
    BundleManifestError,
    BundleValidation,
    EmbeddingSpec,
    load_manifest,
    validate_bundle,
)

logger = logging.getLogger("ragbot.providers.embedding")

__all__ = [
    "EMBEDDING_BLOCKED",
    "EMBED_INPUT_SERIALIZATION",
    "EMBED_NORMALIZATION",
    "EmbeddingArtifactBlocked",
    "EmbeddingProviderError",
    "EmbeddingRuntimeUnavailable",
    "LocalEmbeddingProvider",
    "build_embedding_provider",
]

#: Input serialization recorded in index fingerprints.
EMBED_INPUT_SERIALIZATION = "verbatim-text-v1"
#: Fallback normalization identity when no manifest is available.
EMBED_NORMALIZATION = "manifest-declared-v1"


def _bounded(text: str, limit: int = 200) -> str:
    cleaned = "".join(ch if ch.isprintable() or ch == " " else " " for ch in text)
    return " ".join(cleaned.split())[:limit]


class EmbeddingProviderError(RuntimeError):
    """Base embedding-provider failure (never a Qdrant failure)."""

    code = "embedding_provider_error"


class EmbeddingArtifactBlocked(EmbeddingProviderError):
    code = EMBEDDING_BLOCKED

    def __init__(self, reasons: Sequence[str] = ()) -> None:
        detail = "; ".join(reasons[:3]) or "embedding artifacts unavailable"
        super().__init__(f"{EMBEDDING_BLOCKED}: {_bounded(detail)}")
        self.reasons = tuple(reasons)


class EmbeddingRuntimeUnavailable(EmbeddingProviderError):
    code = "embedding_runtime_unavailable"


EncoderFactory = Callable[..., Any]


def _default_encoder_factory(
    model_path: str, *, local_files_only: bool, trust_remote_code: bool
) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingRuntimeUnavailable(
            "local embedding runtime is not installed "
            "(install the backend 'embed' extra); no model was downloaded"
        ) from exc
    return SentenceTransformer(
        model_path,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
    )


class LocalEmbeddingProvider:
    """Offline embedding provider over validated bundle artifacts."""

    provider_name = "embedded_local"

    def __init__(
        self,
        *,
        bundle_root: Path,
        spec: EmbeddingSpec | None,
        artifact_ok: bool,
        artifact_reasons: Sequence[str] = (),
        encoder_factory: EncoderFactory | None = None,
    ) -> None:
        self._bundle_root = Path(bundle_root)
        self._spec = spec
        self._artifact_ok = artifact_ok
        self._artifact_reasons = tuple(artifact_reasons)
        self._encoder_factory = encoder_factory or _default_encoder_factory
        self._encoder: Any | None = None
        self._lock = threading.Lock()
        # Fingerprint-visible identities (read by the indexing layer).
        self.input_serialization = EMBED_INPUT_SERIALIZATION
        self.normalization = spec.normalization if spec else EMBED_NORMALIZATION
        self.model_id = spec.model_id if spec else None
        self.dimension = spec.dimension if spec else None

    # -- identity / fingerprint -------------------------------------------------

    @property
    def spec(self) -> EmbeddingSpec | None:
        return self._spec

    @property
    def artifact_ok(self) -> bool:
        return self._artifact_ok

    @property
    def artifact_reasons(self) -> tuple[str, ...]:
        return self._artifact_reasons

    @property
    def fingerprint_extra(self) -> dict[str, Any]:
        """Compatibility-relevant identity beyond the base components."""
        if self._spec is None:
            return {}
        return embedding_fingerprint_extra(self._spec)

    def diagnostics(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model_id": self.model_id,
            "artifact_status": "ready" if self._artifact_ok else EMBEDDING_BLOCKED,
            "dimension": self.dimension,
            "normalization": self.normalization,
            "loaded": self._encoder is not None,
        }

    # -- lifecycle ----------------------------------------------------------------

    def _ensure_encoder(self) -> Any:
        if self._encoder is not None:
            return self._encoder
        if not self._artifact_ok or self._spec is None:
            raise EmbeddingArtifactBlocked(self._artifact_reasons)
        model_dir = (self._bundle_root / self._spec.model_relative_dir).resolve()
        encoder = self._encoder_factory(
            str(model_dir), local_files_only=True, trust_remote_code=False
        )
        self._encoder = encoder
        return encoder

    def close(self) -> None:
        with self._lock:
            encoder, self._encoder = self._encoder, None
        if encoder is not None:
            close = getattr(encoder, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    logger.debug("embedding encoder close failed", exc_info=True)

    # -- embedding ------------------------------------------------------------------

    def embed(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []
        for item in items:
            if not isinstance(item, str):
                raise TypeError("embedding inputs must be strings")
            if not item:
                raise ValueError("embedding inputs must not be empty strings")
        if not self._artifact_ok or self._spec is None:
            raise EmbeddingArtifactBlocked(self._artifact_reasons)
        spec = self._spec
        effective_batch = batch_size or spec.max_batch_size
        if isinstance(effective_batch, bool) or effective_batch <= 0:
            raise ValueError("batch_size must be positive")
        effective_batch = min(effective_batch, spec.max_batch_size, 1024)
        encoder = self._ensure_encoder()
        results: list[list[float]] = []
        with self._lock:
            for start in range(0, len(items), effective_batch):
                batch = items[start : start + effective_batch]
                try:
                    raw = encoder.encode(
                        batch,
                        normalize_embeddings=(spec.normalization == "l2"),
                        show_progress_bar=False,
                    )
                except EmbeddingProviderError:
                    raise
                except Exception as exc:
                    raise EmbeddingRuntimeUnavailable(
                        f"local embedding runtime failed: {_bounded(str(exc))}"
                    ) from exc
                rows = raw.tolist() if hasattr(raw, "tolist") else raw
                results.extend(self._validate_rows(rows, len(batch)))
        return results

    def _validate_rows(self, rows: Any, expected: int) -> list[list[float]]:
        spec = self._spec
        assert spec is not None  # narrowed by embed()
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
            raise EmbeddingRuntimeUnavailable(
                "embedding runtime returned a malformed result"
            )
        if len(rows) != expected:
            raise EmbeddingRuntimeUnavailable(
                f"embedding runtime returned {len(rows)} vectors for {expected} inputs"
            )
        validated: list[list[float]] = []
        for row in rows:
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
                raise EmbeddingRuntimeUnavailable("embedding vector is malformed")
            if len(row) != spec.dimension:
                raise EmbeddingRuntimeUnavailable(
                    f"embedding dimension {len(row)} != configured {spec.dimension}"
                )
            vector: list[float] = []
            for value in row:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise EmbeddingRuntimeUnavailable("embedding value is not a number")
                number = float(value)
                if not math.isfinite(number):
                    raise EmbeddingRuntimeUnavailable("embedding value is not finite")
                vector.append(number)
            validated.append(vector)
        return validated


def embedding_fingerprint_extra(spec: EmbeddingSpec) -> dict[str, Any]:
    """Compatibility-relevant embedding identity (index fingerprint)."""
    artifact_digest = hashlib.sha256(
        ",".join(sorted(a.sha256 for a in spec.artifacts)).encode("utf-8")
    ).hexdigest()
    return {
        "embedding_runtime": spec.provider_identity,
        "embedding_runtime_version": spec.runtime_version,
        "embedding_model_revision": spec.revision,
        "embedding_artifact_digest": artifact_digest,
        "preprocessing_version": spec.preprocessing_version,
        "pooling": spec.pooling,
        "preprocessing": spec.preprocessing,
        "truncation_policy": spec.truncation_policy,
        "max_input_tokens": spec.max_input_tokens,
    }


def bundle_embedding_identity(
    bundle_root: Path,
) -> tuple[str | None, dict[str, Any], str]:
    """Manifest identity without hashing (readiness/fingerprint checks).

    Returns ``(model_id, fingerprint_extra, normalization)``; identity
    is ``(None, {}, EMBED_NORMALIZATION)`` when the manifest cannot be
    parsed — which necessarily mismatches any stored index.
    """
    try:
        manifest = load_manifest(Path(bundle_root))
    except BundleManifestError:
        return None, {}, EMBED_NORMALIZATION
    spec = manifest.embedding
    return spec.model_id, embedding_fingerprint_extra(spec), spec.normalization


def build_embedding_provider(
    settings: Settings,
    *,
    validation: BundleValidation | None = None,
    encoder_factory: EncoderFactory | None = None,
) -> LocalEmbeddingProvider:
    """Build the provider, validating the bundle (hashes) if needed.

    Standalone callers (worker/CLI) validate once here. The API
    lifespan passes its shared validation to avoid re-hashing.
    """
    bundle_root = settings.resolved_runtime_bundle_dir
    resolved = validation if validation is not None else validate_bundle(bundle_root)
    spec = resolved.manifest.embedding if resolved.manifest is not None else None
    return LocalEmbeddingProvider(
        bundle_root=bundle_root,
        spec=spec,
        artifact_ok=resolved.embedding_ok and spec is not None,
        artifact_reasons=resolved.embedding.reasons,
        encoder_factory=encoder_factory,
    )

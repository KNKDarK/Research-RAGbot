"""Strictly-offline local cross-encoder reranking provider (Phase 5B).

Offline contract — no code path here can reach a model hub:

* The loader is only ever handed an explicit local directory
  (``RAG_RERANKER_MODEL_PATH``). The configured model *name*
  (``RAG_RERANKER_MODEL``) is identity/metadata only and is never
  passed to a loader, so a bare name like ``BAAI/bge-reranker-v2-m3``
  cannot trigger a Hub lookup/download.
* The local directory is validated for the artifacts a
  sentence-transformers ``CrossEncoder`` snapshot needs
  (``config.json``, weights, tokenizer files) before any load.
* Loader kwargs are adapted by inspecting the installed
  ``CrossEncoder`` signature: ``trust_remote_code=False`` is always
  passed when supported (custom remote code fails explicitly
  instead), and ``local_files_only=True`` is passed when supported.
* No process-wide environment is mutated (no ``HF_HOME`` /
  ``HF_HUB_OFFLINE`` / ``TRANSFORMERS_OFFLINE`` tricks).
* Construction, ``is_available()``, and ``availability_error()``
  perform no imports of the heavy runtime and no network activity;
  the model loads lazily on first scoring use, and a load failure
  is latched — later calls fail fast instead of retrying per query.

Obtaining the model is a separate manual operator action (see the
backend README); the application never downloads it. Errors never
contain absolute paths, query text, or passage contents.
"""

from __future__ import annotations

import importlib.util
import inspect
import math
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "LocalCrossEncoderReranker",
    "RerankerError",
    "RerankerUnavailable",
]

_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin", "model.onnx")
_TOKENIZER_FILES = (
    "tokenizer_config.json",
    "tokenizer.json",
    "spiece.model",
    "tokenizer.model",
)
#: Deterministic char-level guard used only when the loaded model
#: exposes no usable tokenizer truncation. This is a plain character
#: bound, NOT a token count.
_FALLBACK_MAX_CHARS = 4096
_ERROR_LIMIT = 200


class RerankerError(RuntimeError):
    """Base error for reranking failures (service falls back to RRF)."""

    code = "reranker_error"


class RerankerUnavailable(RerankerError):
    """The local reranking runtime/model is not available offline."""

    code = "reranker_unavailable"


def _runtime_available() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def _missing_artifacts(root: Path) -> list[str]:
    missing: list[str] = []
    if not (root / "config.json").is_file():
        missing.append("config.json")
    if not any((root / name).is_file() for name in _WEIGHT_FILES):
        missing.append("model weights (model.safetensors/pytorch_model.bin/model.onnx)")
    if not any((root / name).is_file() for name in _TOKENIZER_FILES):
        missing.append("tokenizer files (tokenizer_config.json/tokenizer.json)")
    return missing


def _bounded(text: str) -> str:
    return " ".join(text.split())[:_ERROR_LIMIT]


class LocalCrossEncoderReranker:
    """Sentence-transformers CrossEncoder, local-directory only.

    ``model`` is identity/metadata (reported in config/health);
    ``model_path`` is the explicit local snapshot directory the
    loader receives. At most ``concurrency`` scoring calls run
    inside the model at once (bounded semaphore); with the default
    concurrency of 1, inference is fully serialised — CPU-first.
    """

    def __init__(
        self,
        model: str,
        *,
        model_path: str | Path | None = None,
        batch_size: int = 4,
        concurrency: int = 1,
    ) -> None:
        self._model = model
        self._model_path = Path(model_path) if model_path else None
        self._batch_size = batch_size
        self._semaphore = threading.BoundedSemaphore(concurrency)
        self._load_lock = threading.Lock()
        self._encoder: Any = None
        self._load_error: str | None = None

    @property
    def model(self) -> str:
        return self._model

    # -- availability -----------------------------------------------------------

    def availability_error(self) -> str | None:
        """Specific, path-free reason scoring cannot run, or None.

        Cheap and side-effect free: package-spec check, settings
        check, and artifact ``stat`` calls only — no heavy import,
        no model load, no network.
        """
        if self._load_error is not None:
            return self._load_error
        if not _runtime_available():
            return (
                "sentence-transformers is not installed; install the "
                "optional rerank extra (see backend README) or disable "
                "reranking"
            )
        if self._model_path is None:
            return (
                "RAG_RERANKER_MODEL_PATH is not set; reranking requires "
                "an explicit local model directory (no hub lookup is "
                "attempted)"
            )
        if not self._model_path.is_dir():
            return "configured local reranker model directory does not exist"
        missing = _missing_artifacts(self._model_path)
        if missing:
            return (
                "local reranker model directory is incomplete; missing: "
                + ", ".join(missing)
            )
        return None

    def is_available(self) -> bool:
        return self.availability_error() is None

    # -- loading ------------------------------------------------------------------

    def _load(self) -> Any:
        if self._encoder is not None:
            return self._encoder
        with self._load_lock:
            if self._encoder is not None:
                return self._encoder
            if self._load_error is not None:
                raise RerankerUnavailable(self._load_error)
            reason = self.availability_error()
            if reason is not None:
                raise RerankerUnavailable(reason)
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RerankerUnavailable(
                    "sentence-transformers is not installed; install the "
                    "optional rerank extra (see backend README) or disable "
                    "reranking"
                ) from exc
            kwargs: dict[str, Any] = {}
            parameters: Any
            try:
                parameters = inspect.signature(CrossEncoder.__init__).parameters
            except (TypeError, ValueError):  # pragma: no cover - exotic builds
                parameters = {}
            if "trust_remote_code" in parameters:
                kwargs["trust_remote_code"] = False
            if "local_files_only" in parameters:
                kwargs["local_files_only"] = True
            try:
                # Only the validated local directory is passed — never
                # the bare model name.
                encoder = CrossEncoder(str(self._model_path), **kwargs)
            except Exception as exc:
                self._load_error = _bounded(
                    "local reranker model failed to load "
                    f"(model {self._model!r}): {exc}; not retrying in "
                    "this process (restart to retry after fixing the "
                    "local artifacts)"
                )
                raise RerankerError(self._load_error) from exc
            self._encoder = encoder
            return encoder

    def close(self) -> None:
        """Release the loaded model (shutdown/tests). Idempotent.

        A latched load failure is kept: fixing artifacts requires a
        process restart, which bounds reload behaviour.
        """
        with self._load_lock:
            self._encoder = None

    # -- scoring --------------------------------------------------------------------

    def _truncate(self, encoder: Any, texts: list[str]) -> list[str]:
        """Deterministic input-length bound before inference.

        Uses the model's own tokenizer + ``max_length`` when exposed
        (real tokenizer truncation); otherwise falls back to a
        plain character cap. Word-token estimates are never treated
        as tokenizer counts.
        """
        tokenizer = getattr(encoder, "tokenizer", None)
        max_length = getattr(encoder, "max_length", None)
        if (
            tokenizer is not None
            and hasattr(tokenizer, "encode")
            and hasattr(tokenizer, "decode")
            and isinstance(max_length, int)
            and max_length > 0
        ):
            truncated: list[str] = []
            for text in texts:
                ids = tokenizer.encode(text, add_special_tokens=False)
                if len(ids) > max_length:
                    ids = ids[:max_length]
                    truncated.append(tokenizer.decode(ids))
                else:
                    truncated.append(text)
            return truncated
        return [text[:_FALLBACK_MAX_CHARS] for text in texts]

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        encoder = self._load()
        prepared = self._truncate(encoder, list(texts))
        with self._semaphore:
            try:
                raw = encoder.predict(
                    [(query, text) for text in prepared],
                    batch_size=self._batch_size,
                )
            except Exception as exc:
                raise RerankerError(
                    f"cross-encoder scoring failed: {_bounded(str(exc))}"
                ) from exc
        scores: list[float] = []
        for value in raw:
            numeric = float(value)
            if not math.isfinite(numeric):
                raise RerankerError("cross-encoder returned a non-finite score")
            scores.append(numeric)
        return scores

"""Local cross-encoder reranking provider (Phase 5B).

Reranking is **optional and off by default**
(``RAG_RERANKER_ENABLED``). When enabled, the wired provider is
:class:`LocalCrossEncoderReranker`: a conservative, CPU-oriented
local scorer backed by ``sentence-transformers``' ``CrossEncoder``
when that optional package is installed.

Honesty constraints baked into this provider:

* construction and ``is_available()`` never import the heavy
  runtime and never download anything — ``is_available()`` only
  checks whether the package is importable;
* the model is loaded lazily on the first ``score()`` call, which
  happens only when an operator explicitly enabled reranking (on
  such a machine the configured model may be fetched by the
  library on first use; this sandbox/offline path never does);
* any failure (missing package, load error, scoring error) raises
  :class:`RerankerUnavailable`/:class:`RerankerError`, and the
  retrieval service falls back to the deterministic RRF order,
  recording the fallback in diagnostics — reranking can never
  break or silently reorder retrieval.
"""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Sequence
from typing import Any

__all__ = [
    "LocalCrossEncoderReranker",
    "RerankerError",
    "RerankerUnavailable",
]


class RerankerError(RuntimeError):
    """Base error for reranking failures (service falls back to RRF)."""

    code = "reranker_error"


class RerankerUnavailable(RerankerError):
    """The local reranking runtime/model is not available."""

    code = "reranker_unavailable"


def _sentence_transformers_available() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


class LocalCrossEncoderReranker:
    """Sentence-transformers CrossEncoder behind the reranker protocol.

    ``score(query, texts)`` returns one finite float per text, in
    input order (higher = more relevant). The encoder is loaded
    lazily; see the module docstring for the download caveat.
    """

    def __init__(self, model: str, *, batch_size: int = 16) -> None:
        self._model = model
        self._batch_size = batch_size
        self._encoder: Any = None

    @property
    def model(self) -> str:
        return self._model

    def is_available(self) -> bool:
        """True when the optional runtime package is importable.

        Deliberately does NOT load (or download) the model.
        """
        return _sentence_transformers_available()

    def _load(self) -> Any:
        if self._encoder is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RerankerUnavailable(
                    "sentence-transformers is not installed; install the "
                    "optional reranking extra or set "
                    "RAG_RERANKER_ENABLED=false (retrieval falls back to RRF)"
                ) from exc
            try:
                self._encoder = CrossEncoder(self._model)
            except Exception as exc:
                raise RerankerError(
                    f"failed to load cross-encoder model {self._model!r}: {exc}"
                ) from exc
        return self._encoder

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        encoder = self._load()
        try:
            raw = encoder.predict(
                [(query, text) for text in texts],
                batch_size=self._batch_size,
            )
        except Exception as exc:
            raise RerankerError(f"cross-encoder scoring failed: {exc}") from exc
        scores: list[float] = []
        for value in raw:
            numeric = float(value)
            if not math.isfinite(numeric):
                raise RerankerError("cross-encoder returned a non-finite score")
            scores.append(numeric)
        return scores

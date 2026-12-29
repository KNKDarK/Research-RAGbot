"""Real local cross-encoder integration test (Phase 5B hardening).

Runs ONLY when the optional sentence-transformers runtime is
installed AND an explicitly configured local model directory
(``RAG_RERANKER_MODEL_PATH``) already exists with complete
artifacts. It never downloads anything (the provider is
strictly-offline by construction) and skips cleanly otherwise —
a skip is unverified live-model behavior, reported as such.
"""

from __future__ import annotations

import importlib.util
import os

import pytest

from ragbot.providers.reranking import LocalCrossEncoderReranker

pytestmark = pytest.mark.integration


def test_real_local_cross_encoder_offline_inference() -> None:
    model_path = os.environ.get("RAG_RERANKER_MODEL_PATH", "").strip()
    if importlib.util.find_spec("sentence_transformers") is None:
        pytest.skip(
            "sentence-transformers not installed; real reranker "
            "unverified (install the optional rerank extra to run)"
        )
    if not model_path:
        pytest.skip(
            "RAG_RERANKER_MODEL_PATH not set; real reranker unverified "
            "(point it at a manually downloaded local model directory)"
        )
    provider = LocalCrossEncoderReranker(
        os.environ.get("RAG_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
        model_path=model_path,
        batch_size=4,
        concurrency=1,
    )
    reason = provider.availability_error()
    if reason is not None:
        pytest.skip(f"local reranker artifacts incomplete/unavailable: {reason}")
    try:
        texts = ["deep neural networks learn representations", "cooking pasta today"]
        first = provider.score("neural networks", texts)
        second = provider.score("neural networks", texts)
        assert len(first) == 2 == len(second)
        assert all(isinstance(score, float) for score in first)
        assert first == second  # deterministic CPU inference
    finally:
        provider.close()

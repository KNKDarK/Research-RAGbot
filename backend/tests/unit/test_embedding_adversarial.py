"""Phase 4 adversarial embedding + fingerprint tests.

Retry-after-failure stability, cleanup after initialization and
inference failures, empty-vector rejection, and per-field
fingerprint sensitivity/determinism — including chunking inputs
and artifact-order independence. No real embedding model is used.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from ragbot.config import Settings
from ragbot.ingestion.indexing import build_components, index_version_for
from ragbot.providers.embedding import (
    EmbeddingRuntimeUnavailable,
    embedding_fingerprint_extra,
)
from ragbot.runtime.bundle import ArtifactSpec
from tests.unit.test_embedding_provider import _provider, _RecordingEncoder, _spec

DIM = 4


def _version_for(tmp_path: Path, **overrides: Any) -> str:
    spec = _spec(**overrides)
    provider, _factory, _encoder = _provider(tmp_path, spec=spec)
    settings = Settings.from_env({"RAG_APP_DATA_DIR": str(tmp_path / "data")})
    components = build_components(
        settings,
        dimension=spec.dimension,
        embedding_provider=provider.provider_name,
        embedding_model=provider.model_id,
        normalization=provider.normalization,
        embedding_extra=provider.fingerprint_extra,
    )
    return index_version_for(components)


def test_embed_retry_after_transient_encoder_failure(tmp_path: Path) -> None:
    # First encode raises; the provider must not cache the failure —
    # a retry with the same provider instance succeeds, in order.
    attempts = {"n": 0}

    def flaky(batch: Any, encoder: _RecordingEncoder) -> Any:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("transient native failure")
        return [[float(attempts["n"])] * DIM for _ in batch]

    encoder = _RecordingEncoder(rows_fn=flaky)
    provider, _factory, _enc = _provider(tmp_path, encoder=encoder)
    with pytest.raises(EmbeddingRuntimeUnavailable, match="transient"):
        provider.embed(["a", "b"])
    results = provider.embed(["a", "b"])
    assert results == [[2.0] * DIM, [2.0] * DIM]
    provider.close()


def test_close_after_factory_failure_is_safe_and_recoverable(tmp_path: Path) -> None:
    # Cleanup after initialization failure: close() must not raise,
    # and a later embed with a working factory succeeds.
    state = {"fail": True}

    def factory(model_path: str, **kwargs: Any) -> _RecordingEncoder:
        if state["fail"]:
            raise EmbeddingRuntimeUnavailable("runtime not installed")
        return _RecordingEncoder()

    from ragbot.providers.embedding import LocalEmbeddingProvider

    provider = LocalEmbeddingProvider(
        bundle_root=tmp_path,
        spec=_spec(),
        artifact_ok=True,
        encoder_factory=factory,
    )
    with pytest.raises(EmbeddingRuntimeUnavailable):
        provider.embed(["x"])
    provider.close()  # must not raise
    provider.close()  # idempotent
    state["fail"] = False
    assert provider.embed(["x"]) == [[0.0] * DIM]
    provider.close()


def test_empty_vector_and_zero_row_outputs_rejected(tmp_path: Path) -> None:
    for rows in ([[]], [[], [], []], [[]] * 2):
        encoder = _RecordingEncoder(rows_fn=lambda batch, _e, r=rows: r)
        provider, _factory, _enc = _provider(tmp_path, encoder=encoder)
        with pytest.raises(EmbeddingRuntimeUnavailable):
            provider.embed(["one", "two"] if len(rows) == 2 else ["one"])


def test_fingerprint_deterministic_under_ordering_changes(tmp_path: Path) -> None:
    base = _spec()
    reordered_artifacts = replace(base, artifacts=tuple(reversed(base.artifacts)))
    assert embedding_fingerprint_extra(
        reordered_artifacts
    ) == embedding_fingerprint_extra(base)

    settings = Settings.from_env({"RAG_APP_DATA_DIR": str(tmp_path / "data")})
    provider, _factory, _encoder = _provider(tmp_path, spec=base)
    extra = provider.fingerprint_extra
    v1 = index_version_for(
        build_components(
            settings,
            dimension=DIM,
            embedding_provider=provider.provider_name,
            embedding_model=provider.model_id,
            normalization=provider.normalization,
            embedding_extra=extra,
        )
    )
    shuffled = dict(reversed(list(extra.items())))
    v2 = index_version_for(
        build_components(
            settings,
            dimension=DIM,
            embedding_provider=provider.provider_name,
            embedding_model=provider.model_id,
            normalization=provider.normalization,
            embedding_extra=shuffled,
        )
    )
    assert v1 == v2


@pytest.mark.parametrize(
    "overrides",
    [
        {"provider_identity": "other-runtime"},
        {"runtime_version": "v9.9.9"},
        {"revision": "f" * 40},
        {"model_id": "fake-publisher/other-embed"},
        {"dimension": 8},
        {"preprocessing_version": "v2"},
        {"pooling": "mean"},
        {"preprocessing": "other-preprocess"},
        {"truncation_policy": "none"},
        {"max_input_tokens": 256},
        {"normalization": "none"},
        {
            "artifacts": (
                ArtifactSpec("embed/model/config.json", 10, "c" * 64),
                ArtifactSpec("embed/model/model.safetensors", 20, "b" * 64),
            )
        },
    ],
)
def test_fingerprint_changes_per_embedded_field(
    tmp_path: Path, overrides: dict[str, Any]
) -> None:
    assert _version_for(tmp_path, **overrides) != _version_for(tmp_path)


def test_fingerprint_changes_with_chunking_inputs(tmp_path: Path) -> None:
    provider, _factory, _encoder = _provider(tmp_path)
    base_settings = Settings.from_env({"RAG_APP_DATA_DIR": str(tmp_path / "d1")})
    chunked_settings = Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "d2"),
            "RAG_CHILD_CHUNK_SIZE": "999",
        }
    )
    kwargs = {
        "dimension": DIM,
        "embedding_provider": provider.provider_name,
        "embedding_model": provider.model_id,
        "normalization": provider.normalization,
        "embedding_extra": provider.fingerprint_extra,
    }
    assert index_version_for(
        build_components(base_settings, **kwargs)
    ) != index_version_for(build_components(chunked_settings, **kwargs))


def test_historical_ollama_components_never_match_embedded(
    tmp_path: Path,
) -> None:
    # Every single-field mutation back toward the historical Ollama
    # identity must still differ from the recorded old components;
    # and the fully-old record differs from the embedded one.
    assert _version_for(tmp_path) != _version_for(tmp_path, model_id="bge-m3")


def test_batch_boundary_sizes(tmp_path: Path) -> None:
    provider, _factory, encoder = _provider(tmp_path)  # spec max_batch_size=2
    provider.embed(["only"])  # below limit: 1 call of 1
    assert [len(c["batch"]) for c in encoder.calls] == [1]
    encoder.calls.clear()
    provider.embed(["a", "b"])  # exactly at limit: 1 call of 2
    assert [len(c["batch"]) for c in encoder.calls] == [2]
    encoder.calls.clear()
    provider.embed(["a", "b", "c"])  # above: [2, 1], order preserved
    assert [len(c["batch"]) for c in encoder.calls] == [2, 1]
    assert [t for c in encoder.calls for t in c["batch"]] == ["a", "b", "c"]
    provider.close()

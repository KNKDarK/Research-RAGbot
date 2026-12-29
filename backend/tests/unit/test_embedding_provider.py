"""§5 LocalEmbeddingProvider tests with a recording fake encoder.

No real embedding model is loaded: the encoder factory is injected
and records every call, which also proves offline enforcement
(``local_files_only=True``, ``trust_remote_code=False``) and lazy
loading. Artifact failures stay distinct from runtime failures and
from Qdrant failures.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from ragbot.config import Settings
from ragbot.ingestion.indexing import build_components
from ragbot.providers.embedding import (
    EMBEDDING_BLOCKED,
    EmbeddingArtifactBlocked,
    EmbeddingProviderError,
    EmbeddingRuntimeUnavailable,
    LocalEmbeddingProvider,
    embedding_fingerprint_extra,
)
from ragbot.runtime.bundle import ArtifactSpec, EmbeddingSpec, LicenseInfo

DIM = 4


def _spec(**overrides: Any) -> EmbeddingSpec:
    values: dict[str, Any] = {
        "provider_identity": "embedded_local",
        "runtime_version": "v0.1.0",
        "model_id": "fake-publisher/fake-embed",
        "revision": "0123456789abcdef0123456789abcdef01234567",
        "model_relative_dir": "embed/model",
        "artifacts": (
            ArtifactSpec("embed/model/config.json", 10, "a" * 64),
            ArtifactSpec("embed/model/model.safetensors", 20, "b" * 64),
        ),
        "dimension": DIM,
        "pooling": "cls",
        "preprocessing": "fake-preprocess-v1",
        "truncation_policy": "longest-first",
        "max_input_tokens": 512,
        "normalization": "l2",
        "preprocessing_version": "v1",
        "max_batch_size": 2,
        "license": LicenseInfo(name="Fake License", redistribution=True),
    }
    values.update(overrides)
    return EmbeddingSpec(**values)


class _FakeArray:
    """Minimal numpy-like result exposing ``tolist()``."""

    def __init__(self, rows: list[list[Any]]) -> None:
        self._rows = rows

    def tolist(self) -> list[list[Any]]:
        return self._rows


class _RecordingEncoder:
    def __init__(self, rows_fn: Any = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.closed = 0
        self._counter = 0
        self._rows_fn = rows_fn

    def encode(self, batch: Any, **kwargs: Any) -> Any:
        self.calls.append({"batch": list(batch), "kwargs": dict(kwargs)})
        if self._rows_fn is not None:
            return self._rows_fn(batch, self)
        rows = []
        for _ in batch:
            rows.append([float(self._counter)] * DIM)
            self._counter += 1
        return _FakeArray(rows)

    def close(self) -> None:
        self.closed += 1


class _Factory:
    def __init__(self, encoder: _RecordingEncoder) -> None:
        self.encoder = encoder
        self.calls: list[dict[str, Any]] = []

    def __call__(self, model_path: str, **kwargs: Any) -> _RecordingEncoder:
        self.calls.append({"model_path": model_path, "kwargs": dict(kwargs)})
        return self.encoder


def _provider(
    tmp_path: Path,
    encoder: _RecordingEncoder | None = None,
    *,
    spec: EmbeddingSpec | None = None,
    artifact_ok: bool = True,
    reasons: tuple[str, ...] = (),
) -> tuple[LocalEmbeddingProvider, _Factory, _RecordingEncoder]:
    encoder = encoder or _RecordingEncoder()
    factory = _Factory(encoder)
    provider = LocalEmbeddingProvider(
        bundle_root=tmp_path,
        spec=spec if spec is not None else _spec(),
        artifact_ok=artifact_ok,
        artifact_reasons=reasons,
        encoder_factory=factory,
    )
    return provider, factory, encoder


def test_lazy_loading_factory_not_called_until_embed(tmp_path: Path) -> None:
    provider, factory, _encoder = _provider(tmp_path)
    assert factory.calls == []
    provider.embed(["hello"])
    assert len(factory.calls) == 1


def test_empty_batch_returns_empty_without_invoking_model(tmp_path: Path) -> None:
    provider, factory, encoder = _provider(tmp_path)
    assert provider.embed([]) == []
    assert factory.calls == []
    assert encoder.calls == []


def test_batching_preserves_order_and_one_vector_per_input(tmp_path: Path) -> None:
    provider, _factory, encoder = _provider(tmp_path)
    results = provider.embed(["a", "bb", "ccc", "dddd", "eeeee"])
    assert [len(call["batch"]) for call in encoder.calls] == [2, 2, 1]
    assert [row[0] for row in results] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert all(len(row) == DIM for row in results)


def test_explicit_batch_size_and_spec_cap(tmp_path: Path) -> None:
    provider, _factory, encoder = _provider(tmp_path)
    provider.embed(["a", "b", "c"], batch_size=1)
    assert [len(call["batch"]) for call in encoder.calls] == [1, 1, 1]
    encoder.calls.clear()
    provider.embed(["a", "b", "c", "d", "e"], batch_size=999)
    # Capped by the spec maximum (2), never exceeds it.
    assert [len(call["batch"]) for call in encoder.calls] == [2, 2, 1]


def test_batch_size_zero_means_default_and_negative_rejected(tmp_path: Path) -> None:
    provider, _factory, encoder = _provider(tmp_path)
    provider.embed(["a", "b", "c"], batch_size=0)
    assert [len(call["batch"]) for call in encoder.calls] == [2, 1]
    with pytest.raises(ValueError):
        provider.embed(["a"], batch_size=-1)
    with pytest.raises(ValueError):
        provider.embed(["a"], batch_size=True)  # type: ignore[arg-type]


def test_input_validation(tmp_path: Path) -> None:
    provider, factory, encoder = _provider(tmp_path)
    with pytest.raises(ValueError):
        provider.embed([""])
    with pytest.raises(TypeError):
        provider.embed([b"bytes"])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        provider.embed([123])  # type: ignore[list-item]
    # Validation happens before the model is touched.
    assert factory.calls == []
    assert encoder.calls == []


def test_offline_enforcement_and_model_path(tmp_path: Path) -> None:
    provider, factory, _encoder = _provider(tmp_path)
    provider.embed(["x"])
    assert len(factory.calls) == 1
    kwargs = factory.calls[0]["kwargs"]
    assert kwargs["local_files_only"] is True
    assert kwargs["trust_remote_code"] is False
    expected = (tmp_path / "embed/model").resolve()
    assert factory.calls[0]["model_path"] == str(expected)


def test_normalization_flag_follows_spec(tmp_path: Path) -> None:
    provider, _factory, encoder = _provider(tmp_path, spec=_spec(normalization="l2"))
    provider.embed(["x"])
    assert encoder.calls[0]["kwargs"]["normalize_embeddings"] is True

    provider2, _f2, encoder2 = _provider(tmp_path, spec=_spec(normalization="none"))
    provider2.embed(["x"])
    assert encoder2.calls[0]["kwargs"]["normalize_embeddings"] is False


def _provider_returning(rows: Any, tmp_path: Path) -> LocalEmbeddingProvider:
    encoder = _RecordingEncoder(rows_fn=lambda batch, _enc: rows)
    provider, _factory, _enc = _provider(tmp_path, encoder=encoder)
    return provider


@pytest.mark.parametrize(
    "rows",
    [
        [[0.0] * (DIM - 1)],  # wrong dimension
        [[0.0] * (DIM + 1)],  # wrong dimension
        [[math.nan] * DIM],  # NaN
        [[math.inf] * DIM],  # +inf
        [[-math.inf] * DIM],  # -inf
        [["x"] * DIM],  # non-numeric
        [[True] * DIM],  # bool is not a number here
        [[None] * DIM],  # None value
        [],  # row-count mismatch for one input
        "not-rows",  # malformed result
        None,  # malformed result
        [42],  # malformed row
    ],
)
def test_malformed_encoder_output_rejected(tmp_path: Path, rows: Any) -> None:
    provider = _provider_returning(rows, tmp_path)
    with pytest.raises(EmbeddingRuntimeUnavailable):
        provider.embed(["one"])


def test_plain_list_output_accepted(tmp_path: Path) -> None:
    provider = _provider_returning([[1, 2, 3, 4]], tmp_path)
    assert provider.embed(["one"]) == [[1.0, 2.0, 3.0, 4.0]]


def test_encoder_runtime_failure_mapping(tmp_path: Path) -> None:
    def boom(batch: Any, _enc: Any) -> Any:
        raise RuntimeError("native crash")

    provider = _provider_returning(None, tmp_path)
    encoder = _RecordingEncoder(rows_fn=boom)
    provider2, _f, _e = _provider(tmp_path, encoder=encoder)
    with pytest.raises(EmbeddingRuntimeUnavailable, match="native crash"):
        provider2.embed(["x"])
    assert provider.artifact_ok  # untouched provider still fine


def test_encoder_provider_error_propagates_as_is(tmp_path: Path) -> None:
    sentinel = EmbeddingRuntimeUnavailable("already mapped")

    def boom(batch: Any, _enc: Any) -> Any:
        raise sentinel

    encoder = _RecordingEncoder(rows_fn=boom)
    provider, _factory, _enc = _provider(tmp_path, encoder=encoder)
    with pytest.raises(EmbeddingRuntimeUnavailable) as caught:
        provider.embed(["x"])
    assert caught.value is sentinel


def test_artifact_blocked_distinct_from_runtime(tmp_path: Path) -> None:
    provider, factory, encoder = _provider(
        tmp_path,
        artifact_ok=False,
        reasons=("embedding.embed_model: missing file",),
    )
    with pytest.raises(EmbeddingArtifactBlocked) as caught:
        provider.embed(["x"])
    assert caught.value.code == EMBEDDING_BLOCKED
    assert EMBEDDING_BLOCKED in str(caught.value)
    assert not isinstance(caught.value, EmbeddingRuntimeUnavailable)
    assert factory.calls == []
    assert encoder.calls == []


def test_missing_spec_blocks_even_when_artifact_ok(tmp_path: Path) -> None:
    provider = LocalEmbeddingProvider(
        bundle_root=tmp_path,
        spec=None,
        artifact_ok=True,
        encoder_factory=_Factory(_RecordingEncoder()),
    )
    with pytest.raises(EmbeddingArtifactBlocked):
        provider.embed(["x"])
    assert provider.fingerprint_extra == {}
    assert provider.model_id is None


def test_close_releases_encoder_once(tmp_path: Path) -> None:
    provider, factory, encoder = _provider(tmp_path)
    provider.embed(["x"])
    provider.close()
    provider.close()
    assert encoder.closed == 1
    # Re-embedding after close reloads lazily (factory called again).
    provider.embed(["y"])
    assert len(factory.calls) == 2
    provider.close()


def test_fingerprint_extra_keys_and_sensitivity() -> None:
    spec = _spec()
    extra = embedding_fingerprint_extra(spec)
    assert set(extra) == {
        "embedding_runtime",
        "embedding_runtime_version",
        "embedding_model_revision",
        "embedding_artifact_digest",
        "preprocessing_version",
        "pooling",
        "preprocessing",
        "truncation_policy",
        "max_input_tokens",
    }
    assert embedding_fingerprint_extra(_spec()) == extra  # stable
    assert embedding_fingerprint_extra(replace(spec, revision="f" * 40)) != extra
    assert (
        embedding_fingerprint_extra(replace(spec, preprocessing_version="v2")) != extra
    )
    assert embedding_fingerprint_extra(replace(spec, max_input_tokens=1024)) != extra
    changed_artifacts = replace(
        spec,
        artifacts=(ArtifactSpec("embed/model/config.json", 10, "c" * 64),),
    )
    assert embedding_fingerprint_extra(changed_artifacts) != extra
    assert embedding_fingerprint_extra(replace(spec, runtime_version="v9.9.9")) != extra


def test_embedded_components_never_match_historical_ollama_components(
    tmp_path: Path,
) -> None:
    """Old Ollama indexes stay incompatible (non-destructively)."""
    settings = Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "data"),
            "RAG_RUNTIME_BUNDLE_DIR": str(tmp_path / "bundle"),
        }
    )
    provider, _factory, _encoder = _provider(tmp_path)
    embedded = build_components(
        settings,
        dimension=DIM,
        embedding_provider=provider.provider_name,
        embedding_model=provider.model_id,
        normalization=provider.normalization,
        embedding_extra=provider.fingerprint_extra,
    ).to_dict()
    historical_ollama = dict(embedded)
    historical_ollama.update(
        {
            "embedding_provider": "ollama",
            "embedding_model": "bge-m3",
            "embedding_extra": {},
        }
    )
    assert embedded["embedding_provider"] == "embedded_local"
    assert embedded["embedding_extra"] != {}
    assert embedded != historical_ollama
    # The historical record itself is untouched by the comparison.
    assert historical_ollama["embedding_provider"] == "ollama"


def test_provider_identity_surface(tmp_path: Path) -> None:
    provider, _factory, _encoder = _provider(tmp_path)
    assert provider.provider_name == "embedded_local"
    assert provider.model_id == "fake-publisher/fake-embed"
    assert provider.dimension == DIM
    assert isinstance(provider.artifact_reasons, tuple)
    diagnostics = provider.diagnostics()
    assert diagnostics["provider"] == "embedded_local"
    assert diagnostics["artifact_status"] == "ready"
    assert isinstance(diagnostics["loaded"], bool)
    assert issubclass(EmbeddingArtifactBlocked, EmbeddingProviderError)

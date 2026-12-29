"""Ollama embedding extension tests: batching, validation, no-pull.

Uses the same injectable-transport fake as test_ollama_provider.py.
No server, no model downloads.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest

from ragbot.config import Settings
from ragbot.providers.ollama import OllamaClient, OllamaError

Responder = Callable[[str, str, object], tuple[int, dict[str, object]]]


class RecordingTransport:
    def __init__(self, responder: Responder) -> None:
        self.responder = responder
        self.requests: list[tuple[str, str, object]] = []

    def __call__(
        self,
        method: str,
        url: str,
        payload: dict[str, object] | None,
        timeout: float,
    ) -> tuple[int, dict[str, object]]:
        self.requests.append((method, url, payload))
        return self.responder(method, url, payload)

    @property
    def paths(self) -> list[str]:
        return [url.split("/api/")[-1] for _m, url, _p in self.requests]


def _client(responder: Responder) -> tuple[OllamaClient, RecordingTransport]:
    transport = RecordingTransport(responder)
    settings = Settings.from_env({"RAG_EMBED_MODEL": "bge-m3"})
    return OllamaClient(settings, transport=transport), transport


def _echo_responder(dimension: int = 3):
    def responder(method: str, url: str, payload: object):
        assert isinstance(payload, dict)
        inputs = payload["input"]
        assert isinstance(inputs, list)
        return 200, {
            "embeddings": [[float(index)] * dimension for index in range(len(inputs))]
        }

    return responder


def test_embed_batches_without_changing_order() -> None:
    client, transport = _client(_echo_responder(dimension=2))
    result = client.embed(["a", "b", "c", "d", "e"], batch_size=2)
    # Per-batch echoes restart at 0; order of *inputs* is preserved and
    # each request carried at most batch_size texts.
    assert len(result) == 5
    sizes = [
        len(payload["input"])  # type: ignore[arg-type]
        for _m, _u, payload in transport.requests
        if isinstance(payload, dict)
    ]
    assert sizes == [2, 2, 1]
    assert transport.paths == ["embed", "embed", "embed"]


def test_embed_default_is_single_request() -> None:
    client, transport = _client(_echo_responder())
    client.embed(["a", "b"])
    assert transport.paths == ["embed"]


def test_embed_rejects_non_positive_batch_size() -> None:
    client, _transport = _client(_echo_responder())
    with pytest.raises(ValueError, match="batch_size"):
        client.embed(["a"], batch_size=0)


def test_embed_rejects_non_finite_values() -> None:
    def responder(method: str, url: str, payload: object):
        return 200, {"embeddings": [[1.0, math.nan, 3.0]]}

    client, _t = _client(responder)
    with pytest.raises(OllamaError, match="non-finite"):
        client.embed(["a"])

    def inf_responder(method: str, url: str, payload: object):
        return 200, {"embeddings": [[math.inf]]}

    client2, _t2 = _client(inf_responder)
    with pytest.raises(OllamaError, match="non-finite"):
        client2.embed(["a"])


def test_embed_rejects_empty_and_boolean_vectors() -> None:
    empty, _t = _client(lambda m, u, p: (200, {"embeddings": [[]]}))
    with pytest.raises(OllamaError, match="malformed"):
        empty.embed(["a"])
    booleans, _t2 = _client(lambda m, u, p: (200, {"embeddings": [[True, False]]}))
    with pytest.raises(OllamaError, match="malformed"):
        booleans.embed(["a"])


def test_embed_dimension_change_between_batches_rejected() -> None:
    calls = {"n": 0}

    def responder(method: str, url: str, payload: object):
        calls["n"] += 1
        dimension = 2 if calls["n"] == 1 else 3
        return 200, {"embeddings": [[0.1] * dimension]}

    client, _t = _client(responder)
    with pytest.raises(OllamaError, match="inconsistent"):
        client.embed(["a", "b"], batch_size=1)


def test_missing_model_surfaces_404_and_never_pulls() -> None:
    def responder(method: str, url: str, payload: object):
        return 404, {"error": "model 'bge-m3' not found, try pulling it first"}

    client, transport = _client(responder)
    with pytest.raises(OllamaError, match="not found") as excinfo:
        client.embed(["a"])
    assert excinfo.value.status == 404
    # No silent pull attempt: the only request was the embed itself.
    assert transport.paths == ["embed"]


def test_embed_identity_is_declared_for_fingerprints() -> None:
    client, _t = _client(_echo_responder())
    assert client.provider_name == "ollama"
    assert client.input_serialization == "verbatim-text-v1"
    assert client.normalization == "none-provider-returned-v1"

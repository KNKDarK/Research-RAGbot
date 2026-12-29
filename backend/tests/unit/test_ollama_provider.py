"""Unit tests for the Ollama provider using a fake transport.

These never contact a server and never download models; the real-server
counterpart lives in ``tests/integration`` behind the ``integration``
marker.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from ragbot.config import ConfigurationError, Settings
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

Call = tuple[str, str, "dict[str, object] | None", float]
Responder = Callable[
    [str, str, "dict[str, object] | None"], tuple[int, dict[str, object]]
]
FIXTURE_LLM_TAG = "local-qwen-fixture:2b"


class FakeTransport:
    def __init__(self, responder: Responder) -> None:
        self._responder = responder
        self.calls: list[Call] = []

    def __call__(
        self,
        method: str,
        url: str,
        payload: dict[str, object] | None,
        timeout: float,
    ) -> tuple[int, dict[str, object]]:
        self.calls.append((method, url, payload, timeout))
        return self._responder(method, url, payload)


def _client(
    responder: Responder, *, with_llm: bool = True
) -> tuple[OllamaClient, FakeTransport]:
    env = {"RAG_LLM_MODEL": FIXTURE_LLM_TAG} if with_llm else {}
    transport = FakeTransport(responder)
    return OllamaClient(Settings.from_env(env), transport=transport), transport


def _unused(method: str, url: str, payload: object) -> tuple[int, dict[str, object]]:
    raise AssertionError(f"transport must not be called ({method} {url} {payload!r})")


def test_client_satisfies_provider_interfaces() -> None:
    client, _ = _client(lambda m, u, p: (200, {}))
    assert isinstance(client, EmbeddingProvider)
    assert isinstance(client, GenerationProvider)
    assert isinstance(client, ModelCatalogProvider)


def test_is_available_true_and_false_paths() -> None:
    ok, _ = _client(lambda m, u, p: (200, {"version": "0.0.0"}))
    assert ok.is_available() is True

    refused, _ = _client(
        lambda m, u, p: (_ for _ in ()).throw(OllamaUnavailable("refused"))
    )
    assert refused.is_available() is False

    error, _ = _client(lambda m, u, p: (500, {"error": "boom"}))
    assert error.is_available() is False


def test_version_parsing_and_malformed_response() -> None:
    client, _ = _client(lambda m, u, p: (200, {"version": " 1.2.3 "}))
    assert client.version() == "1.2.3"

    malformed, _ = _client(lambda m, u, p: (200, {}))
    with pytest.raises(OllamaError, match="version"):
        malformed.version()


def test_list_models_and_exact_match_only() -> None:
    body = {"models": [{"name": FIXTURE_LLM_TAG}, {"name": "other:1b"}]}
    client, _ = _client(lambda m, u, p: (200, body))
    assert client.list_models() == [FIXTURE_LLM_TAG, "other:1b"]
    assert client.is_model_available(FIXTURE_LLM_TAG) is True
    # Exactness: prefixes / partial tags must never match a configured tag.
    assert client.is_model_available("local-qwen-fixture") is False
    assert client.is_model_available("local-qwen-fixture:2") is False
    with pytest.raises(ValueError, match="non-empty"):
        client.is_model_available("  ")


def test_list_models_malformed_entry_raises() -> None:
    client, _ = _client(lambda m, u, p: (200, {"models": [{"digest": "x"}]}))
    with pytest.raises(OllamaError, match="malformed"):
        client.list_models()


def test_embed_posts_to_api_embed_with_configured_model() -> None:
    def responder(
        method: str, url: str, payload: object
    ) -> tuple[int, dict[str, object]]:
        assert method == "POST"
        assert url.endswith("/api/embed")
        assert payload == {"model": "bge-m3", "input": ["alpha", "beta"]}
        return 200, {"embeddings": [[1, 2, 3], [4, 5, 6]]}

    client, transport = _client(responder)
    assert client.embed(["alpha", "beta"]) == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert len(transport.calls) == 1


def test_embed_rejects_empty_input_without_calling_transport() -> None:
    client, transport = _client(_unused)
    with pytest.raises(ValueError, match="at least one"):
        client.embed([])
    with pytest.raises(ValueError, match=r"texts\[0\]"):
        client.embed(["   "])
    assert transport.calls == []


def test_embed_rejects_count_and_dimension_mismatch() -> None:
    short, _ = _client(lambda m, u, p: (200, {"embeddings": [[1.0]]}))
    with pytest.raises(OllamaError, match="one embedding per input"):
        short.embed(["a", "b"])

    ragged, _ = _client(lambda m, u, p: (200, {"embeddings": [[1.0, 2.0], [3.0]]}))
    with pytest.raises(OllamaError, match="inconsistent"):
        ragged.embed(["a", "b"])


def test_http_error_surfaces_status() -> None:
    client, _ = _client(lambda m, u, p: (404, {"error": "model not found"}))
    with pytest.raises(OllamaError, match="404"):
        client.embed(["a"])


def test_generate_uses_exact_configured_tag_and_settings_options() -> None:
    def responder(
        method: str, url: str, payload: object
    ) -> tuple[int, dict[str, object]]:
        assert url.endswith("/api/generate")
        assert isinstance(payload, dict)
        assert payload["model"] == FIXTURE_LLM_TAG
        assert payload["stream"] is False  # no streaming/mid-generation mutation
        assert payload["options"] == {
            "temperature": 0.1,
            "num_ctx": 8192,
            "num_predict": 1024,
        }
        return 200, {"response": "grounded answer"}

    client, _ = _client(responder)
    assert client.generate("question?") == "grounded answer"


def test_generate_without_configured_tag_never_calls_transport() -> None:
    client, transport = _client(_unused, with_llm=False)
    with pytest.raises(ConfigurationError, match="ollama list"):
        client.generate("question?")
    assert transport.calls == []


def test_generate_rejects_blank_prompt_without_calling_transport() -> None:
    client, transport = _client(_unused)
    with pytest.raises(ValueError, match="prompt"):
        client.generate("   ")
    assert transport.calls == []


def test_invoke_with_retry_recovers_and_uses_injected_sleep() -> None:
    sleeps: list[float] = []
    attempts = {"count": 0}

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("temporary failure")
        return "ok"

    result = invoke_with_retry(flaky, base_delay=0.0, sleep=sleeps.append)
    assert result == "ok"
    assert attempts["count"] == 3
    assert sleeps == [0.0, 0.0]  # base_delay=0 keeps jitter at exactly 0


def test_invoke_with_retry_raises_last_error_after_exhaustion() -> None:
    attempts = {"count": 0}

    def always_fails() -> None:
        attempts["count"] += 1
        raise RuntimeError(f"failure {attempts['count']}")

    with pytest.raises(RuntimeError, match="failure 3"):
        invoke_with_retry(
            always_fails, max_retries=2, base_delay=0.0, sleep=lambda _: None
        )
    assert attempts["count"] == 3

    with pytest.raises(ValueError, match="max_retries"):
        invoke_with_retry(lambda: None, max_retries=-1, sleep=lambda _: None)

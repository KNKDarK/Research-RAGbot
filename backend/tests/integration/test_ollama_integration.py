"""Live-Ollama integration tests (marker: ``integration``).

Run explicitly with ``pytest -m integration`` on a machine where a
local Ollama server is already running. These tests never pull or
download a model. The version/catalog test only reads metadata; the
embedding test runs inference *only* when the configured embedding
model is already installed locally, and skips otherwise. Safe to skip
when Ollama is absent (the default in CI/sandboxes without a server).
A skip here is NOT verification of real BGE-M3 behaviour.
"""

from __future__ import annotations

import math

import pytest

from ragbot.config import Settings
from ragbot.providers.ollama import OllamaClient

pytestmark = pytest.mark.integration


def test_ollama_version_and_model_list_if_server_reachable() -> None:
    client = OllamaClient(Settings.from_env(), timeout=2.0)
    if not client.is_available():
        pytest.skip("local Ollama server is not reachable")
    assert client.version()
    assert isinstance(client.list_models(), list)


def test_embed_smoke_when_embed_model_already_present() -> None:
    settings = Settings.from_env()
    client = OllamaClient(settings, timeout=30.0)
    if not client.is_available():
        pytest.skip("local Ollama server is not reachable")
    if not client.is_model_available(settings.embed_model):
        pytest.skip(
            f"embedding model {settings.embed_model!r} not installed locally; "
            "not pulling it (run `ollama pull` yourself to enable this test)"
        )
    vectors = client.embed(["The quick brown fox jumps over the lazy dog."])
    assert len(vectors) == 1
    assert len(vectors[0]) > 0
    assert all(math.isfinite(value) for value in vectors[0])

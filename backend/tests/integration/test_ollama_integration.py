"""Live-Ollama integration tests (marker: ``integration``).

Run explicitly with ``pytest -m integration`` on a machine where a
local Ollama server is already running. These tests only *read*
server version/model metadata: they never pull/download a model and
never run inference, so they are safe to skip when Ollama is absent
(the default in CI/sandboxes without a server).
"""

from __future__ import annotations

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

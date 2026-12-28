"""Unit tests for Phase 1 configuration extraction.

No network, no Ollama server, and no model downloads are involved.
The model strings below are test fixtures supplied through the
environment mapping; they are not shipped defaults.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from ragbot.config import ConfigurationError, ExecutionMode, Settings

FIXTURE_LLM_TAG = "local-qwen-fixture:2b"
BACKEND_ROOT = Path(__file__).resolve().parents[2]


def test_defaults_are_cpu_safe_loopback_and_documented() -> None:
    settings = Settings.from_env({})
    assert settings.bind_host == "127.0.0.1"
    assert settings.api_port == 8000
    assert settings.execution_mode is ExecutionMode.AUTO
    assert settings.embed_model == "bge-m3"
    assert settings.reranker_model == "BAAI/bge-reranker-v2-m3"
    assert settings.num_ctx == 8192
    assert settings.num_predict == 1024
    assert settings.temperature == 0.1
    assert settings.child_chunk_size == 350
    assert settings.child_chunk_overlap == 50
    assert settings.parent_target_size == 1200
    assert settings.dense_candidates == 30
    assert settings.lexical_candidates == 30
    assert settings.generation_slots == 1
    assert settings.ingestion_workers == 1
    assert settings.offload_observation_seconds == 30
    assert settings.offload_cooldown_seconds == 120
    assert settings.offload_max_layer_step == 2
    assert settings.offload_min_improvement == 0.15
    assert settings.qdrant_url == "http://127.0.0.1:6333"
    assert settings.data_dir == Path("data")


def test_no_llm_model_is_invented_by_default() -> None:
    settings = Settings.from_env({})
    assert settings.llm_model is None
    with pytest.raises(ConfigurationError, match="ollama list"):
        settings.require_llm_model()


def test_exact_local_llm_tag_from_env_is_used_verbatim() -> None:
    settings = Settings.from_env({"RAG_LLM_MODEL": f"  {FIXTURE_LLM_TAG}  "})
    assert settings.require_llm_model() == FIXTURE_LLM_TAG


@pytest.mark.parametrize(
    "placeholder",
    ["replace_with_exact_local_qwen_3_5_2b_tag", "your_exact_qwen_model_tag"],
)
def test_placeholder_llm_tags_are_rejected(placeholder: str) -> None:
    with pytest.raises(ConfigurationError, match="placeholder"):
        Settings.from_env({"RAG_LLM_MODEL": placeholder})


def test_ollama_url_precedence_and_legacy_fallback() -> None:
    legacy_only = Settings.from_env({"OLLAMA_HOST": "http://localhost:9999/"})
    assert legacy_only.ollama_url == "http://localhost:9999"

    both = Settings.from_env(
        {
            "OLLAMA_HOST": "http://localhost:9999",
            "RAG_OLLAMA_URL": "http://127.0.0.1:11434/",
        }
    )
    assert both.ollama_url == "http://127.0.0.1:11434"


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"RAG_API_PORT": "0"}, "api_port"),
        ({"RAG_API_PORT": "not-a-number"}, "RAG_API_PORT"),
        ({"RAG_TEMPERATURE": "2.5"}, "temperature"),
        ({"RAG_TEMPERATURE": "warm"}, "RAG_TEMPERATURE"),
        ({"RAG_EXECUTION_MODE": "turbo"}, "RAG_EXECUTION_MODE"),
        ({"RAG_RERANKER_ENABLED": "maybe"}, "RAG_RERANKER_ENABLED"),
        ({"RAG_QDRANT_URL": "qdrant.local"}, "qdrant_url"),
        ({"RAG_OLLAMA_URL": "ftp://localhost:11434"}, "ollama_url"),
        (
            {"RAG_CHILD_CHUNK_SIZE": "100", "RAG_CHILD_CHUNK_OVERLAP": "100"},
            "child_chunk_overlap",
        ),
        (
            {"RAG_PARENT_TARGET_SIZE": "10", "RAG_CHILD_CHUNK_SIZE": "350"},
            "parent_target_size",
        ),
        ({"RAG_OFFLOAD_MIN_IMPROVEMENT": "1.5"}, "offload_min_improvement"),
        ({"RAG_GENERATION_SLOTS": "0"}, "generation_slots"),
    ],
)
def test_invalid_env_values_raise_configuration_error(
    env: dict[str, str], match: str
) -> None:
    with pytest.raises(ConfigurationError, match=match):
        Settings.from_env(env)


def test_boolean_and_execution_mode_parsing() -> None:
    settings = Settings.from_env(
        {"RAG_RERANKER_ENABLED": "false", "RAG_EXECUTION_MODE": "cpu"}
    )
    assert settings.reranker_enabled is False
    assert settings.execution_mode is ExecutionMode.CPU


def test_from_env_does_not_mutate_os_environ() -> None:
    before = dict(os.environ)
    Settings.from_env({"RAG_LLM_MODEL": FIXTURE_LLM_TAG})
    assert dict(os.environ) == before


def test_importing_backend_modules_sets_no_gpu_env_overrides() -> None:
    """Guard: unlike legacy engine.py, backend imports set no HSA/GPU env."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {"HSA_OVERRIDE_GFX_VERSION", "OLLAMA_NUM_GPU", "OLLAMA_GPU_OVERHEAD"}
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os, ragbot.config, ragbot.providers.ollama;"
                "assert 'HSA_OVERRIDE_GFX_VERSION' not in os.environ;"
                "assert 'OLLAMA_NUM_GPU' not in os.environ;"
                "assert 'OLLAMA_GPU_OVERHEAD' not in os.environ"
            ),
        ],
        cwd=BACKEND_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_storage_paths_default_under_app_data_dir(tmp_path: Path) -> None:
    settings = Settings.from_env({"RAG_APP_DATA_DIR": str(tmp_path / "appdata")})
    assert settings.app_data_dir == tmp_path / "appdata"
    assert settings.resolved_database_path == tmp_path / "appdata" / "ragbot.sqlite3"
    assert settings.resolved_files_dir == tmp_path / "appdata" / "files"
    assert settings.resolved_runtime_dir == tmp_path / "appdata" / "runtime"
    # Construction alone creates nothing on disk.
    assert not (tmp_path / "appdata").exists()


def test_app_data_dir_takes_precedence_over_legacy_data_dir(tmp_path: Path) -> None:
    settings = Settings.from_env(
        {
            "RAG_DATA_DIR": str(tmp_path / "legacy"),
            "RAG_APP_DATA_DIR": str(tmp_path / "target"),
            "RAG_DATABASE_PATH": str(tmp_path / "custom" / "state.sqlite3"),
            "RAG_LOG_LEVEL": "debug",
        }
    )
    assert settings.data_dir == tmp_path / "target"
    assert settings.resolved_database_path == tmp_path / "custom" / "state.sqlite3"
    assert settings.log_level == "DEBUG"


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"RAG_BIND_HOST": "0.0.0.0"}, "all-interfaces"),
        ({"RAG_BIND_HOST": "::"}, "all-interfaces"),
        ({"RAG_LOG_LEVEL": "TRACE"}, "log_level"),
        ({"RAG_DATABASE_PATH": "state.txt"}, "database_path"),
        (
            {"RAG_FILES_DIR": "same", "RAG_RUNTIME_DIR": "same"},
            "disjoint",
        ),
        (
            {
                "RAG_APP_DATA_DIR": "appdata",
                "RAG_DATABASE_PATH": "appdata/files/ragbot.sqlite3",
            },
            "inside files_dir",
        ),
    ],
)
def test_unsafe_or_contradictory_storage_config_rejected(
    env: dict[str, str], match: str
) -> None:
    with pytest.raises(ConfigurationError, match=match):
        Settings.from_env(env)


def test_worker_settings_defaults_and_env_overrides() -> None:
    defaults = Settings.from_env({})
    assert defaults.ingestion_lease_seconds == 120
    assert defaults.ingestion_poll_interval_seconds == 1.0
    assert defaults.ingestion_max_attempts == 3
    overridden = Settings.from_env(
        {
            "RAG_INGESTION_LEASE_SECONDS": "30",
            "RAG_INGESTION_POLL_INTERVAL_SECONDS": "0.25",
            "RAG_INGESTION_MAX_ATTEMPTS": "5",
        }
    )
    assert overridden.ingestion_lease_seconds == 30
    assert overridden.ingestion_poll_interval_seconds == 0.25
    assert overridden.ingestion_max_attempts == 5


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"RAG_INGESTION_LEASE_SECONDS": "0"}, "ingestion_lease_seconds"),
        ({"RAG_INGESTION_MAX_ATTEMPTS": "-1"}, "ingestion_max_attempts"),
        ({"RAG_INGESTION_POLL_INTERVAL_SECONDS": "0"}, "ingestion_poll_interval"),
        ({"RAG_INGESTION_POLL_INTERVAL_SECONDS": "soon"}, "RAG_INGESTION_POLL"),
    ],
)
def test_invalid_worker_settings_rejected(env: dict[str, str], match: str) -> None:
    with pytest.raises(ConfigurationError, match=match):
        Settings.from_env(env)

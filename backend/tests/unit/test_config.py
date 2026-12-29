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
    assert settings.resolved_runtime_bundle_dir == Path("data/runtime-bundle")
    assert settings.llama_idle_unload_seconds == 120.0
    assert settings.llama_batch_size == 128
    assert settings.llama_micro_batch_size == 32
    assert settings.reranker_model == "BAAI/bge-reranker-v2-m3"
    assert settings.num_ctx == 4096
    assert settings.num_predict == 768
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


def test_no_model_bundle_is_invented_by_default() -> None:
    settings = Settings.from_env({})
    # No model identity is invented: the bundle root is a location to
    # supply verified artifacts, never a default model.
    assert settings.resolved_runtime_bundle_dir == Path("data/runtime-bundle")


def test_bundle_dir_from_env_is_used_verbatim(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    settings = Settings.from_env({"RAG_RUNTIME_BUNDLE_DIR": f"  {bundle}  "})
    assert settings.resolved_runtime_bundle_dir == bundle


def test_legacy_provider_env_vars_are_ignored() -> None:
    # Old external-provider variables must never be interpreted as
    # embedded bundle settings or used as hidden fallbacks.
    settings = Settings.from_env(
        {
            "RAG_LLM_MODEL": "replace_with_exact_local_qwen_3_5_2b_tag",
            "RAG_EMBED_MODEL": "bge-m3",
            "RAG_OLLAMA_URL": "ftp://localhost:11434",
            "OLLAMA_HOST": "http://localhost:9999",
        }
    )
    assert settings.resolved_runtime_bundle_dir == Path("data/runtime-bundle")
    assert settings.num_ctx == 4096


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
        ({"RAG_LLAMA_IDLE_UNLOAD_SECONDS": "5"}, "llama_idle_unload_seconds"),
        ({"RAG_LLAMA_IDLE_UNLOAD_SECONDS": "-1"}, "llama_idle_unload_seconds"),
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


def test_idle_unload_zero_disables_explicitly() -> None:
    settings = Settings.from_env({"RAG_LLAMA_IDLE_UNLOAD_SECONDS": "0"})
    assert settings.llama_idle_unload_seconds == 0.0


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
        if key not in {"HSA_OVERRIDE_GFX_VERSION"}
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os, ragbot.config, ragbot.providers.llama_cpp, ragbot.runtime.supervisor;"
                "assert 'HSA_OVERRIDE_GFX_VERSION' not in os.environ;"
                "assert 'RAGBOT_INSTANCE_ID' not in os.environ"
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


def test_indexing_settings_defaults_and_env_overrides() -> None:
    defaults = Settings.from_env({})
    assert defaults.indexing_lease_seconds == 300
    assert defaults.indexing_poll_interval_seconds == 1.0
    assert defaults.indexing_max_attempts == 3
    assert defaults.embedding_timeout_seconds == 60.0
    assert defaults.qdrant_timeout_seconds == 30.0
    assert defaults.embedding_batch_size == 32
    assert defaults.qdrant_upsert_batch_size == 64
    assert defaults.qdrant_collection_alias == "ragbot_chunks"
    overridden = Settings.from_env(
        {
            "RAG_INDEXING_LEASE_SECONDS": "600",
            "RAG_INDEXING_POLL_INTERVAL_SECONDS": "0.5",
            "RAG_INDEXING_MAX_ATTEMPTS": "5",
            "RAG_EMBEDDING_TIMEOUT_SECONDS": "120",
            "RAG_QDRANT_TIMEOUT_SECONDS": "10",
            "RAG_EMBEDDING_BATCH_SIZE": "16",
            "RAG_QDRANT_UPSERT_BATCH_SIZE": "128",
            "RAG_QDRANT_COLLECTION_ALIAS": "my_chunks",
        }
    )
    assert overridden.indexing_lease_seconds == 600
    assert overridden.indexing_poll_interval_seconds == 0.5
    assert overridden.indexing_max_attempts == 5
    assert overridden.embedding_timeout_seconds == 120.0
    assert overridden.qdrant_timeout_seconds == 10.0
    assert overridden.embedding_batch_size == 16
    assert overridden.qdrant_upsert_batch_size == 128
    assert overridden.qdrant_collection_alias == "my_chunks"
    # Indexing never depends on a generation bundle.
    assert overridden.resolved_runtime_bundle_dir == Path("data/runtime-bundle")


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"RAG_INDEXING_LEASE_SECONDS": "0"}, "indexing_lease_seconds"),
        ({"RAG_INDEXING_MAX_ATTEMPTS": "-2"}, "indexing_max_attempts"),
        ({"RAG_INDEXING_POLL_INTERVAL_SECONDS": "0"}, "indexing_poll_interval"),
        ({"RAG_EMBEDDING_TIMEOUT_SECONDS": "0"}, "embedding_timeout_seconds"),
        ({"RAG_QDRANT_TIMEOUT_SECONDS": "-1"}, "qdrant_timeout_seconds"),
        ({"RAG_EMBEDDING_BATCH_SIZE": "0"}, "embedding_batch_size"),
        ({"RAG_EMBEDDING_BATCH_SIZE": "2048"}, "embedding_batch_size must be <="),
        ({"RAG_QDRANT_UPSERT_BATCH_SIZE": "0"}, "qdrant_upsert_batch_size"),
        ({"RAG_QDRANT_COLLECTION_ALIAS": "../evil"}, "qdrant_collection_alias"),
        ({"RAG_QDRANT_COLLECTION_ALIAS": "has space"}, "qdrant_collection_alias"),
        ({"RAG_QDRANT_COLLECTION_ALIAS": "-leading"}, "qdrant_collection_alias"),
    ],
)
def test_invalid_indexing_settings_rejected(env: dict[str, str], match: str) -> None:
    with pytest.raises(ConfigurationError, match=match):
        Settings.from_env(env)


def test_retrieval_defaults() -> None:
    settings = Settings.from_env({})
    assert settings.dense_candidates == 30
    assert settings.lexical_candidates == 30
    assert settings.final_evidence_blocks == 6
    assert settings.evidence_token_budget == 4500
    assert settings.rrf_rank_constant == 60
    assert settings.retrieval_max_results == 25


def test_retrieval_settings_from_env() -> None:
    settings = Settings.from_env(
        {
            "RAG_DENSE_CANDIDATES": "12",
            "RAG_LEXICAL_CANDIDATES": "9",
            "RAG_FINAL_EVIDENCE_BLOCKS": "4",
            "RAG_EVIDENCE_TOKEN_BUDGET": "900",
            "RAG_RRF_RANK_CONSTANT": "10",
            "RAG_RETRIEVAL_MAX_RESULTS": "40",
        }
    )
    assert settings.dense_candidates == 12
    assert settings.lexical_candidates == 9
    assert settings.final_evidence_blocks == 4
    assert settings.evidence_token_budget == 900
    assert settings.rrf_rank_constant == 10
    assert settings.retrieval_max_results == 40


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"RAG_DENSE_CANDIDATES": "0"}, "dense_candidates"),
        ({"RAG_LEXICAL_CANDIDATES": "-1"}, "lexical_candidates"),
        ({"RAG_FINAL_EVIDENCE_BLOCKS": "0"}, "final_evidence_blocks"),
        ({"RAG_EVIDENCE_TOKEN_BUDGET": "0"}, "evidence_token_budget"),
        ({"RAG_RRF_RANK_CONSTANT": "0"}, "rrf_rank_constant"),
        ({"RAG_RETRIEVAL_MAX_RESULTS": "0"}, "retrieval_max_results"),
        ({"RAG_RETRIEVAL_MAX_RESULTS": "101"}, "retrieval_max_results must be <="),
    ],
)
def test_invalid_retrieval_settings_rejected(env: dict[str, str], match: str) -> None:
    with pytest.raises(ConfigurationError, match=match):
        Settings.from_env(env)


def test_generation_defaults() -> None:
    settings = Settings.from_env({})
    assert settings.generation_slots == 1
    assert settings.generation_timeout_seconds == 120.0
    assert settings.num_ctx == 4096
    assert settings.num_predict == 768
    assert settings.temperature == 0.1
    # Generation bundle stays optional for startup/indexing/search.
    assert settings.resolved_runtime_bundle_dir == Path("data/runtime-bundle")


def test_generation_settings_from_env() -> None:
    settings = Settings.from_env(
        {
            "RAG_GENERATION_SLOTS": "3",
            "RAG_GENERATION_TIMEOUT_SECONDS": "45",
        }
    )
    assert settings.generation_slots == 3
    assert settings.generation_timeout_seconds == 45.0


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"RAG_GENERATION_SLOTS": "0"}, "generation_slots"),
        ({"RAG_GENERATION_SLOTS": "9"}, "generation_slots must be <="),
        ({"RAG_GENERATION_TIMEOUT_SECONDS": "0"}, "generation_timeout_seconds"),
        ({"RAG_GENERATION_TIMEOUT_SECONDS": "-5"}, "generation_timeout_seconds"),
    ],
)
def test_invalid_generation_settings_rejected(env: dict[str, str], match: str) -> None:
    with pytest.raises(ConfigurationError, match=match):
        Settings.from_env(env)

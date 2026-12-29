"""Backend configuration (Roadmap Phase 1 extraction).

Values, defaults, and ``RAG_*`` names follow the Configuration and
Default RAG Configuration sections of the target README.

Safety properties enforced here:

* No generation/embedding model is invented or defaulted: the
  app-managed embedded bundle (manifest + hash-verified artifacts
  under ``RAG_RUNTIME_BUNDLE_DIR``) is the only source of model
  identity. Absent/invalid artifacts fail closed with
  ``MODEL_ARTIFACT_BLOCKED`` / ``EMBEDDING_ARTIFACT_BLOCKED`` — never
  a download, remote API, or test-fake fallback. Legacy Ollama
  environment variables are not interpreted.
* Importing or constructing settings has no side effects: nothing is
  written to the environment (e.g. no ``HSA_OVERRIDE_GFX_VERSION`` or
  other GPU overrides), no directories are created, and no network
  service is contacted.
* Defaults bind to loopback (``127.0.0.1``) and remain CPU-safe. The
  offload-related values are configuration only in this phase; no GPU
  controller or layer-placement logic lives here, and nothing in this
  module changes model placement.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from urllib.parse import urlparse

__all__ = ["ConfigurationError", "ExecutionMode", "Settings"]


class ConfigurationError(ValueError):
    """Raised when configuration is missing or invalid."""


class ExecutionMode(StrEnum):
    """README execution modes. ``auto`` is CPU-safe startup."""

    AUTO = "auto"
    CPU = "cpu"
    GPU_PREFERRED = "gpu-preferred"


_DEFAULT_QDRANT_URL = "http://127.0.0.1:6333"
_COLLECTION_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}


def _validate_url(field: str, value: str) -> str:
    stripped = value.strip().rstrip("/")
    parsed = urlparse(stripped)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigurationError(
            f"{field} must be an http(s) URL with a host, got {value!r}"
        )
    return stripped


def _require_positive(field: str, value: int, *, allow_zero: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{field} must be an integer, got {value!r}")
    if allow_zero:
        if value < 0:
            raise ConfigurationError(f"{field} must be >= 0, got {value}")
    elif value <= 0:
        raise ConfigurationError(f"{field} must be > 0, got {value}")


@dataclass(frozen=True)
class Settings:
    """Validated backend settings. Construct directly or via ``from_env``."""

    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    # Phase 5B: reranking is opt-in (conservative default OFF). The
    # pre-5B default True was inert (nothing consumed the flag);
    # enabling it by default would degrade every search on machines
    # without the local cross-encoder runtime/model.
    reranker_enabled: bool = False
    # Phase 5B hardening: strictly offline local model directory.
    # None means "not configured": with reranking enabled the
    # provider is unavailable (RRF fallback) — a bare model name is
    # never handed to a loader that could reach a model hub.
    reranker_model_path: str | None = None
    rerank_batch_size: int = 4
    rerank_concurrency: int = 1
    execution_mode: ExecutionMode = ExecutionMode.AUTO
    environment: str = "development"
    bind_host: str = "127.0.0.1"
    api_port: int = 8000
    qdrant_url: str = _DEFAULT_QDRANT_URL
    # Embedded CPU profile (§2 of the migration spec).
    num_ctx: int = 4096
    num_predict: int = 768
    temperature: float = 0.1
    child_chunk_size: int = 350
    child_chunk_overlap: int = 50
    parent_target_size: int = 1200
    dense_candidates: int = 30
    lexical_candidates: int = 30
    rerank_candidates: int = 12
    final_evidence_blocks: int = 6
    evidence_token_budget: int = 4500
    # Phase 4A hybrid retrieval: RRF rank constant and the conservative
    # server-side cap on evidence items returned per search.
    rrf_rank_constant: int = 60
    retrieval_max_results: int = 25
    max_subquestions: int = 3
    # Phase 4B generation: in-process concurrency slots (1 = one
    # streamed answer at a time; excess requests get generation_busy)
    # and the per-request provider timeout (seconds).
    generation_slots: int = 1
    generation_timeout_seconds: float = 120.0
    # Phase 6A multi-paper evidence collection bounds (explicit,
    # validated paper selection; sequential fan-out).
    multi_paper_min_papers: int = 2
    multi_paper_max_papers: int = 12
    multi_paper_max_subquestions: int = 3
    multi_paper_max_tasks: int = 36
    multi_paper_per_paper_limit: int = 4
    multi_paper_total_limit: int = 36
    multi_paper_concurrency: int = 1
    # Phase 6B multi-paper synthesis bounds (note extraction batches
    # and deferred-evidence rounds on top of the 6A bundle).
    multi_paper_notes_max_papers_per_call: int = 4
    multi_paper_max_deferred_rounds: int = 2
    multi_paper_deferred_per_round: int = 4
    # Phase 7A runtime telemetry + cooperative scheduling. Telemetry
    # is bounded in-memory diagnostics only; it never affects
    # retrieval, indexing results, or answers. Interactive leases
    # coordinate background embedding across processes; execution
    # mode above remains placement-inert metadata, as do the
    # offload_observation/cooldown/max_layer_step values (reserved
    # for the future autonomous controller). Phase 7B adds manual,
    # operator-activated profiles only; see profile_transition_wait.
    runtime_telemetry_enabled: bool = True
    runtime_gpu_inspection_enabled: bool = False
    runtime_telemetry_history_size: int = 120
    runtime_telemetry_interval_seconds: float = 5.0
    interactive_lease_ttl_seconds: int = 30
    interactive_lease_heartbeat_seconds: int = 10
    background_poll_interval_seconds: float = 1.0
    # Phase 7B: bounded wait (seconds) for profile transitions and
    # for generation admission while a transition is in progress.
    profile_transition_wait_seconds: float = 60.0
    # Embedded llama.cpp sidecar lifecycle. Idle unload: 0 disables
    # unloading explicitly; positive values must be >= 10s so an
    # accidentally tiny value cannot thrash the sidecar.
    llama_idle_unload_seconds: float = 120.0
    llama_startup_timeout_seconds: float = 120.0
    llama_shutdown_timeout_seconds: float = 10.0
    llama_max_restart_attempts: int = 3
    llama_batch_size: int = 128
    llama_micro_batch_size: int = 32
    llama_mmap_enabled: bool = True
    # Explicit CPU thread override; None = auto-detect (physical
    # cores minus reserve, clamped; see runtime.supervisor).
    cpu_threads: int | None = None
    ingestion_workers: int = 1
    ingestion_lease_seconds: int = 120
    ingestion_poll_interval_seconds: float = 1.0
    ingestion_max_attempts: int = 3
    # Phase 3 indexing: separate lease/poll/retry knobs, provider
    # timeouts, and bounded batch sizes. The Qdrant alias is the stable
    # public name retrieval will use; versioned collections sit behind it.
    indexing_lease_seconds: int = 300
    indexing_poll_interval_seconds: float = 1.0
    indexing_max_attempts: int = 3
    embedding_timeout_seconds: float = 60.0
    qdrant_timeout_seconds: float = 30.0
    embedding_batch_size: int = 32
    qdrant_upsert_batch_size: int = 64
    qdrant_collection_alias: str = "ragbot_chunks"
    offload_observation_seconds: int = 30
    offload_cooldown_seconds: int = 120
    offload_max_layer_step: int = 2
    offload_min_improvement: float = 0.15
    log_level: str = "INFO"
    # ``data_dir`` is the application-data root (aliased as ``app_data_dir``).
    # The three optional paths default, via the ``resolved_*`` properties,
    # to ``<data_dir>/ragbot.sqlite3``, ``<data_dir>/files`` (content-
    # addressed originals, later phase), and ``<data_dir>/runtime``.
    # Configuration never creates these directories; the application
    # lifespan does that at startup.
    data_dir: Path = Path("data")
    database_path: Path | None = None
    files_dir: Path | None = None
    runtime_dir: Path | None = None
    runtime_bundle_dir: Path | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "reranker_model",
            "environment",
            "bind_host",
            "log_level",
            "qdrant_collection_alias",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigurationError(f"{field_name} must be a non-empty string")
            object.__setattr__(self, field_name, value.strip())

        # Accept a plain string for convenience in direct construction.
        if isinstance(self.execution_mode, str) and not isinstance(
            self.execution_mode, ExecutionMode
        ):
            try:
                object.__setattr__(
                    self, "execution_mode", ExecutionMode(self.execution_mode)
                )
            except ValueError as exc:
                raise ConfigurationError(
                    "execution_mode must be one of "
                    f"{sorted(mode.value for mode in ExecutionMode)}, "
                    f"got {self.execution_mode!r}"
                ) from exc

        object.__setattr__(
            self, "qdrant_url", _validate_url("qdrant_url", self.qdrant_url)
        )
        if self.reranker_model_path is not None:
            stripped_path = self.reranker_model_path.strip()
            object.__setattr__(
                self,
                "reranker_model_path",
                stripped_path or None,
            )
        if not 1 <= self.runtime_telemetry_history_size <= 1000:
            raise ConfigurationError(
                "runtime_telemetry_history_size must be between 1 and "
                f"1000, got {self.runtime_telemetry_history_size}"
            )
        if not 0 < self.runtime_telemetry_interval_seconds <= 3600:
            raise ConfigurationError(
                "runtime_telemetry_interval_seconds must be in (0, 3600], "
                f"got {self.runtime_telemetry_interval_seconds}"
            )
        if self.interactive_lease_ttl_seconds < 5:
            raise ConfigurationError(
                "interactive_lease_ttl_seconds must be >= 5, got "
                f"{self.interactive_lease_ttl_seconds}"
            )
        if (
            not 1
            <= self.interactive_lease_heartbeat_seconds
            < (self.interactive_lease_ttl_seconds)
        ):
            raise ConfigurationError(
                "interactive_lease_heartbeat_seconds must be >= 1 and "
                "less than interactive_lease_ttl_seconds, got "
                f"{self.interactive_lease_heartbeat_seconds} vs ttl "
                f"{self.interactive_lease_ttl_seconds}"
            )
        if not 0 < self.background_poll_interval_seconds <= 60:
            raise ConfigurationError(
                "background_poll_interval_seconds must be in (0, 60], "
                f"got {self.background_poll_interval_seconds}"
            )
        if not 0 < self.profile_transition_wait_seconds <= 600:
            raise ConfigurationError(
                "profile_transition_wait_seconds must be in (0, 600], "
                f"got {self.profile_transition_wait_seconds}"
            )
        idle = self.llama_idle_unload_seconds
        if isinstance(idle, bool) or not isinstance(idle, (int, float)):
            raise ConfigurationError(
                f"llama_idle_unload_seconds must be a number, got {idle!r}"
            )
        if not (idle == 0 or 10.0 <= idle <= 86400.0):
            raise ConfigurationError(
                "llama_idle_unload_seconds must be 0 (disable idle "
                f"unloading) or within [10, 86400], got {idle!r}"
            )
        object.__setattr__(self, "llama_idle_unload_seconds", float(idle))
        for _name, _value, _hi in (
            (
                "llama_startup_timeout_seconds",
                self.llama_startup_timeout_seconds,
                600.0,
            ),
            (
                "llama_shutdown_timeout_seconds",
                self.llama_shutdown_timeout_seconds,
                120.0,
            ),
        ):
            if (
                isinstance(_value, bool)
                or not isinstance(_value, (int, float))
                or not 0 < _value <= _hi
            ):
                raise ConfigurationError(
                    f"{_name} must be in (0, {_hi:g}], got {_value!r}"
                )
            object.__setattr__(self, _name, float(_value))
        if (
            isinstance(self.llama_max_restart_attempts, bool)
            or not isinstance(self.llama_max_restart_attempts, int)
            or not 0 <= self.llama_max_restart_attempts <= 10
        ):
            raise ConfigurationError(
                "llama_max_restart_attempts must be an integer in [0, 10], "
                f"got {self.llama_max_restart_attempts!r}"
            )
        if self.cpu_threads is not None and (
            isinstance(self.cpu_threads, bool)
            or not isinstance(self.cpu_threads, int)
            or not 1 <= self.cpu_threads <= 1024
        ):
            raise ConfigurationError(
                f"cpu_threads must be an integer in [1, 1024], got {self.cpu_threads!r}"
            )
        if not isinstance(self.llama_mmap_enabled, bool):
            raise ConfigurationError(
                f"llama_mmap_enabled must be a boolean, got {self.llama_mmap_enabled!r}"
            )
        if self.multi_paper_min_papers > self.multi_paper_max_papers:
            raise ConfigurationError(
                "multi_paper_min_papers must be <= multi_paper_max_papers, "
                f"got {self.multi_paper_min_papers} > {self.multi_paper_max_papers}"
            )
        if not 1 <= self.multi_paper_concurrency <= 4:
            raise ConfigurationError(
                "multi_paper_concurrency must be between 1 and 4, got "
                f"{self.multi_paper_concurrency} (fan-out is sequential "
                "in Phase 6A regardless)"
            )
        if not 1 <= self.rerank_concurrency <= 4:
            raise ConfigurationError(
                "rerank_concurrency must be between 1 and 4 (bounded "
                f"local CPU inference), got {self.rerank_concurrency}"
            )
        object.__setattr__(self, "data_dir", Path(self.data_dir).expanduser())
        for field_name in (
            "database_path",
            "files_dir",
            "runtime_dir",
            "runtime_bundle_dir",
        ):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, Path(value).expanduser())

        log_level = self.log_level.upper()
        if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ConfigurationError(
                "log_level must be one of DEBUG/INFO/WARNING/ERROR/CRITICAL, "
                f"got {self.log_level!r}"
            )
        object.__setattr__(self, "log_level", log_level)

        if self.bind_host in {"0.0.0.0", "::", "*"}:
            raise ConfigurationError(
                "bind_host must not be an all-interfaces address; bind to "
                "127.0.0.1 (the default) for this local-only backend"
            )

        if self.database_path is not None and self.database_path.suffix not in {
            ".sqlite3",
            ".db",
        }:
            raise ConfigurationError(
                f"database_path must end in .sqlite3 or .db, got {self.database_path!r}"
            )
        self._validate_directory_layout()

        if not 1 <= self.api_port <= 65535:
            raise ConfigurationError(
                f"api_port must be in 1..65535, got {self.api_port}"
            )
        if not 0.0 <= self.temperature <= 2.0:
            raise ConfigurationError(
                f"temperature must be in 0..2, got {self.temperature}"
            )
        if not 0.0 <= self.offload_min_improvement <= 1.0:
            raise ConfigurationError(
                "offload_min_improvement must be in 0..1, "
                f"got {self.offload_min_improvement}"
            )

        for field_name in (
            "num_ctx",
            "num_predict",
            "child_chunk_size",
            "parent_target_size",
            "dense_candidates",
            "lexical_candidates",
            "rerank_candidates",
            "final_evidence_blocks",
            "evidence_token_budget",
            "rrf_rank_constant",
            "max_subquestions",
            "generation_slots",
            "multi_paper_min_papers",
            "multi_paper_max_papers",
            "multi_paper_max_subquestions",
            "multi_paper_max_tasks",
            "multi_paper_per_paper_limit",
            "multi_paper_total_limit",
            "multi_paper_notes_max_papers_per_call",
            "multi_paper_max_deferred_rounds",
            "multi_paper_deferred_per_round",
            "runtime_telemetry_history_size",
            "interactive_lease_ttl_seconds",
            "interactive_lease_heartbeat_seconds",
            "llama_batch_size",
            "llama_micro_batch_size",
            "ingestion_workers",
            "ingestion_lease_seconds",
            "ingestion_max_attempts",
            "indexing_lease_seconds",
            "indexing_max_attempts",
        ):
            _require_positive(field_name, getattr(self, field_name))
        _require_positive("retrieval_max_results", self.retrieval_max_results)
        if self.generation_slots > 8:
            raise ConfigurationError(
                "generation_slots must be <= 8 (conservative local-generation "
                f"concurrency bound), got {self.generation_slots}"
            )
        if self.retrieval_max_results > 100:
            raise ConfigurationError(
                "retrieval_max_results must be <= 100 (conservative server cap), "
                f"got {self.retrieval_max_results}"
            )
        for field_name in (
            "embedding_batch_size",
            "qdrant_upsert_batch_size",
            "rerank_batch_size",
        ):
            batch = getattr(self, field_name)
            _require_positive(field_name, batch)
            if batch > 1024:
                raise ConfigurationError(
                    f"{field_name} must be <= 1024 (bounded batches), got {batch}"
                )
        if not _COLLECTION_ALIAS_RE.match(self.qdrant_collection_alias):
            raise ConfigurationError(
                "qdrant_collection_alias must match [A-Za-z0-9][A-Za-z0-9_-]{0,63}, "
                f"got {self.qdrant_collection_alias!r}"
            )
        for field_name in (
            "embedding_timeout_seconds",
            "qdrant_timeout_seconds",
            "generation_timeout_seconds",
            "indexing_poll_interval_seconds",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigurationError(
                    f"{field_name} must be a number > 0, got {value!r}"
                )
            if not value > 0:
                raise ConfigurationError(f"{field_name} must be > 0, got {value!r}")
            object.__setattr__(self, field_name, float(value))
        for field_name in (
            "child_chunk_overlap",
            "offload_observation_seconds",
            "offload_cooldown_seconds",
            "offload_max_layer_step",
        ):
            _require_positive(field_name, getattr(self, field_name), allow_zero=True)

        if (
            isinstance(self.ingestion_poll_interval_seconds, bool)
            or not isinstance(self.ingestion_poll_interval_seconds, (int, float))
            or not self.ingestion_poll_interval_seconds > 0
        ):
            raise ConfigurationError(
                "ingestion_poll_interval_seconds must be a number > 0, "
                f"got {self.ingestion_poll_interval_seconds!r}"
            )
        object.__setattr__(
            self,
            "ingestion_poll_interval_seconds",
            float(self.ingestion_poll_interval_seconds),
        )
        if self.child_chunk_overlap >= self.child_chunk_size:
            raise ConfigurationError(
                "child_chunk_overlap must be smaller than child_chunk_size"
            )
        if self.parent_target_size < self.child_chunk_size:
            raise ConfigurationError("parent_target_size must be >= child_chunk_size")

    # -- derived storage locations -------------------------------------------
    # ``absolute()`` only normalises against the current directory; it
    # creates nothing and follows no symlinks, keeping construction pure.

    @property
    def app_data_dir(self) -> Path:
        """Application-data root (``data_dir``)."""
        return Path(self.data_dir)

    @property
    def resolved_database_path(self) -> Path:
        if self.database_path is not None:
            return Path(self.database_path)
        return self.app_data_dir / "ragbot.sqlite3"

    @property
    def resolved_files_dir(self) -> Path:
        if self.files_dir is not None:
            return Path(self.files_dir)
        return self.app_data_dir / "files"

    @property
    def resolved_runtime_dir(self) -> Path:
        if self.runtime_dir is not None:
            return Path(self.runtime_dir)
        return self.app_data_dir / "runtime"

    @property
    def resolved_runtime_bundle_dir(self) -> Path:
        """App-managed embedded bundle root (manifest + artifacts).

        Defaults to ``<data_dir>/runtime-bundle``; override with
        ``RAG_RUNTIME_BUNDLE_DIR`` to point at an explicitly supplied
        offline bundle. Construction creates nothing.
        """
        if self.runtime_bundle_dir is not None:
            return Path(self.runtime_bundle_dir)
        return self.app_data_dir / "runtime-bundle"

    def _validate_directory_layout(self) -> None:
        database = self.resolved_database_path.absolute()
        files = self.resolved_files_dir.absolute()
        runtime = self.resolved_runtime_dir.absolute()
        bundle = self.resolved_runtime_bundle_dir.absolute()
        if (
            bundle in (files, runtime)
            or bundle in files.parents
            or bundle in runtime.parents
            or files in bundle.parents
            or runtime in bundle.parents
        ):
            raise ConfigurationError(
                "runtime_bundle_dir must be disjoint from files_dir/runtime_dir"
            )
        if database in (files, runtime):
            raise ConfigurationError(
                "database_path must be a file path, not the files/runtime directory"
            )
        if files == runtime or files in runtime.parents or runtime in files.parents:
            raise ConfigurationError(
                "files_dir and runtime_dir must be separate, disjoint directories"
            )
        if files in database.parents:
            raise ConfigurationError(
                "database_path must not be inside files_dir "
                "(reserved for content-addressed original files)"
            )

    def require_runtime_bundle_dir(self) -> Path:
        """Return the resolved embedded-bundle root (may not exist)."""
        return self.resolved_runtime_bundle_dir

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from ``env`` (defaults to ``os.environ``).

        Pure with respect to the passed mapping: ``os.environ`` is read
        only when ``env`` is ``None`` and is never mutated.
        """
        source: Mapping[str, str] = os.environ if env is None else env

        def get_str(name: str, default: str | None = None) -> str | None:
            raw = source.get(name)
            if raw is None or not raw.strip():
                return default
            return raw.strip()

        def get_int(name: str, default: int) -> int:
            raw = source.get(name)
            if raw is None or not raw.strip():
                return default
            try:
                return int(raw.strip())
            except ValueError as exc:
                raise ConfigurationError(
                    f"{name} must be an integer, got {raw!r}"
                ) from exc

        def get_float(name: str, default: float) -> float:
            raw = source.get(name)
            if raw is None or not raw.strip():
                return default
            try:
                return float(raw.strip())
            except ValueError as exc:
                raise ConfigurationError(
                    f"{name} must be a number, got {raw!r}"
                ) from exc

        def get_bool(name: str, default: bool) -> bool:
            raw = source.get(name)
            if raw is None or not raw.strip():
                return default
            normalized = raw.strip().lower()
            if normalized in _TRUE_VALUES:
                return True
            if normalized in _FALSE_VALUES:
                return False
            raise ConfigurationError(
                f"{name} must be a boolean (true/false), got {raw!r}"
            )

        raw_mode = get_str("RAG_EXECUTION_MODE", ExecutionMode.AUTO.value)
        assert raw_mode is not None  # narrowed by the default above
        try:
            execution_mode = ExecutionMode(raw_mode)
        except ValueError as exc:
            raise ConfigurationError(
                "RAG_EXECUTION_MODE must be one of "
                f"{sorted(mode.value for mode in ExecutionMode)}, got {raw_mode!r}"
            ) from exc

        return cls(
            reranker_model=(
                get_str("RAG_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
                or "BAAI/bge-reranker-v2-m3"
            ),
            reranker_enabled=get_bool("RAG_RERANKER_ENABLED", False),
            reranker_model_path=(get_str("RAG_RERANKER_MODEL_PATH", "") or None),
            rerank_batch_size=get_int("RAG_RERANK_BATCH_SIZE", 4),
            rerank_concurrency=get_int("RAG_RERANK_CONCURRENCY", 1),
            execution_mode=execution_mode,
            environment=get_str("RAG_ENV", "development") or "development",
            bind_host=get_str("RAG_BIND_HOST", "127.0.0.1") or "127.0.0.1",
            api_port=get_int("RAG_API_PORT", 8000),
            qdrant_url=get_str("RAG_QDRANT_URL", _DEFAULT_QDRANT_URL)
            or _DEFAULT_QDRANT_URL,
            num_ctx=get_int("RAG_NUM_CTX", 4096),
            num_predict=get_int("RAG_NUM_PREDICT", 768),
            temperature=get_float("RAG_TEMPERATURE", 0.1),
            child_chunk_size=get_int("RAG_CHILD_CHUNK_SIZE", 350),
            child_chunk_overlap=get_int("RAG_CHILD_CHUNK_OVERLAP", 50),
            parent_target_size=get_int("RAG_PARENT_TARGET_SIZE", 1200),
            dense_candidates=get_int("RAG_DENSE_CANDIDATES", 30),
            lexical_candidates=get_int("RAG_LEXICAL_CANDIDATES", 30),
            rerank_candidates=get_int("RAG_RERANK_CANDIDATES", 12),
            final_evidence_blocks=get_int("RAG_FINAL_EVIDENCE_BLOCKS", 6),
            evidence_token_budget=get_int("RAG_EVIDENCE_TOKEN_BUDGET", 4500),
            rrf_rank_constant=get_int("RAG_RRF_RANK_CONSTANT", 60),
            retrieval_max_results=get_int("RAG_RETRIEVAL_MAX_RESULTS", 25),
            max_subquestions=get_int("RAG_MAX_SUBQUESTIONS", 3),
            generation_slots=get_int("RAG_GENERATION_SLOTS", 1),
            multi_paper_min_papers=get_int("RAG_MULTI_PAPER_MIN_PAPERS", 2),
            multi_paper_max_papers=get_int("RAG_MULTI_PAPER_MAX_PAPERS", 12),
            multi_paper_max_subquestions=get_int("RAG_MULTI_PAPER_MAX_SUBQUESTIONS", 3),
            multi_paper_max_tasks=get_int("RAG_MULTI_PAPER_MAX_TASKS", 36),
            multi_paper_per_paper_limit=get_int("RAG_MULTI_PAPER_PER_PAPER_LIMIT", 4),
            multi_paper_total_limit=get_int("RAG_MULTI_PAPER_TOTAL_LIMIT", 36),
            multi_paper_concurrency=get_int("RAG_MULTI_PAPER_CONCURRENCY", 1),
            multi_paper_notes_max_papers_per_call=get_int(
                "RAG_MULTI_PAPER_NOTES_MAX_PAPERS_PER_CALL", 4
            ),
            multi_paper_max_deferred_rounds=get_int(
                "RAG_MULTI_PAPER_MAX_DEFERRED_ROUNDS", 2
            ),
            multi_paper_deferred_per_round=get_int(
                "RAG_MULTI_PAPER_DEFERRED_PER_ROUND", 4
            ),
            runtime_telemetry_enabled=get_bool("RAG_RUNTIME_TELEMETRY_ENABLED", True),
            runtime_gpu_inspection_enabled=get_bool(
                "RAG_RUNTIME_GPU_INSPECTION_ENABLED", False
            ),
            runtime_telemetry_history_size=get_int(
                "RAG_RUNTIME_TELEMETRY_HISTORY_SIZE", 120
            ),
            runtime_telemetry_interval_seconds=get_float(
                "RAG_RUNTIME_TELEMETRY_INTERVAL_SECONDS", 5.0
            ),
            interactive_lease_ttl_seconds=get_int(
                "RAG_INTERACTIVE_LEASE_TTL_SECONDS", 30
            ),
            interactive_lease_heartbeat_seconds=get_int(
                "RAG_INTERACTIVE_LEASE_HEARTBEAT_SECONDS", 10
            ),
            background_poll_interval_seconds=get_float(
                "RAG_BACKGROUND_POLL_INTERVAL_SECONDS", 1.0
            ),
            profile_transition_wait_seconds=get_float(
                "RAG_PROFILE_TRANSITION_WAIT_SECONDS", 60.0
            ),
            llama_idle_unload_seconds=get_float("RAG_LLAMA_IDLE_UNLOAD_SECONDS", 120.0),
            llama_startup_timeout_seconds=get_float(
                "RAG_LLAMA_STARTUP_TIMEOUT_SECONDS", 120.0
            ),
            llama_shutdown_timeout_seconds=get_float(
                "RAG_LLAMA_SHUTDOWN_TIMEOUT_SECONDS", 10.0
            ),
            llama_max_restart_attempts=get_int("RAG_LLAMA_MAX_RESTART_ATTEMPTS", 3),
            llama_batch_size=get_int("RAG_LLAMA_BATCH_SIZE", 128),
            llama_micro_batch_size=get_int("RAG_LLAMA_MICRO_BATCH_SIZE", 32),
            llama_mmap_enabled=get_bool("RAG_LLAMA_MMAP_ENABLED", True),
            cpu_threads=(get_int("RAG_CPU_THREADS", 0) or None),
            generation_timeout_seconds=get_float(
                "RAG_GENERATION_TIMEOUT_SECONDS", 120.0
            ),
            ingestion_workers=get_int("RAG_INGESTION_WORKERS", 1),
            ingestion_lease_seconds=get_int("RAG_INGESTION_LEASE_SECONDS", 120),
            ingestion_poll_interval_seconds=get_float(
                "RAG_INGESTION_POLL_INTERVAL_SECONDS", 1.0
            ),
            ingestion_max_attempts=get_int("RAG_INGESTION_MAX_ATTEMPTS", 3),
            indexing_lease_seconds=get_int("RAG_INDEXING_LEASE_SECONDS", 300),
            indexing_poll_interval_seconds=get_float(
                "RAG_INDEXING_POLL_INTERVAL_SECONDS", 1.0
            ),
            indexing_max_attempts=get_int("RAG_INDEXING_MAX_ATTEMPTS", 3),
            embedding_timeout_seconds=get_float("RAG_EMBEDDING_TIMEOUT_SECONDS", 60.0),
            qdrant_timeout_seconds=get_float("RAG_QDRANT_TIMEOUT_SECONDS", 30.0),
            embedding_batch_size=get_int("RAG_EMBEDDING_BATCH_SIZE", 32),
            qdrant_upsert_batch_size=get_int("RAG_QDRANT_UPSERT_BATCH_SIZE", 64),
            qdrant_collection_alias=(
                get_str("RAG_QDRANT_COLLECTION_ALIAS", "ragbot_chunks")
                or "ragbot_chunks"
            ),
            offload_observation_seconds=get_int("RAG_OFFLOAD_OBSERVATION_SECONDS", 30),
            offload_cooldown_seconds=get_int("RAG_OFFLOAD_COOLDOWN_SECONDS", 120),
            offload_max_layer_step=get_int("RAG_OFFLOAD_MAX_LAYER_STEP", 2),
            offload_min_improvement=get_float("RAG_OFFLOAD_MIN_IMPROVEMENT", 0.15),
            log_level=get_str("RAG_LOG_LEVEL", "INFO") or "INFO",
            # RAG_APP_DATA_DIR (target name) wins over legacy RAG_DATA_DIR.
            data_dir=Path(
                get_str("RAG_APP_DATA_DIR") or get_str("RAG_DATA_DIR", "data") or "data"
            ),
            database_path=(
                Path(value) if (value := get_str("RAG_DATABASE_PATH")) else None
            ),
            files_dir=Path(value) if (value := get_str("RAG_FILES_DIR")) else None,
            runtime_dir=(
                Path(value) if (value := get_str("RAG_RUNTIME_DIR")) else None
            ),
            runtime_bundle_dir=(
                Path(value) if (value := get_str("RAG_RUNTIME_BUNDLE_DIR")) else None
            ),
        )

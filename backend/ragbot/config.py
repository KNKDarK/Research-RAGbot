"""Backend configuration (Roadmap Phase 1 extraction).

Values, defaults, and ``RAG_*`` names follow the Configuration and
Default RAG Configuration sections of the target README.

Safety properties enforced here:

* No Ollama model tag is invented or defaulted: ``llm_model`` has no
  default, placeholder values from documentation examples are rejected,
  and the exact locally configured tag must be supplied via
  ``RAG_LLM_MODEL`` (see ``Settings.require_llm_model``).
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


_DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
_DEFAULT_QDRANT_URL = "http://127.0.0.1:6333"
_PLACEHOLDER_PREFIXES = ("replace_with", "your_", "<")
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

    llm_model: str | None = None
    embed_model: str = "bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_enabled: bool = True
    runtime_provider: str = "ollama"
    execution_mode: ExecutionMode = ExecutionMode.AUTO
    environment: str = "development"
    bind_host: str = "127.0.0.1"
    api_port: int = 8000
    ollama_url: str = _DEFAULT_OLLAMA_URL
    qdrant_url: str = _DEFAULT_QDRANT_URL
    num_ctx: int = 8192
    num_predict: int = 1024
    temperature: float = 0.1
    child_chunk_size: int = 350
    child_chunk_overlap: int = 50
    parent_target_size: int = 1200
    dense_candidates: int = 30
    lexical_candidates: int = 30
    rerank_candidates: int = 20
    final_evidence_blocks: int = 6
    evidence_token_budget: int = 4500
    max_subquestions: int = 3
    generation_slots: int = 1
    ingestion_workers: int = 1
    offload_observation_seconds: int = 30
    offload_cooldown_seconds: int = 120
    offload_max_layer_step: int = 2
    offload_min_improvement: float = 0.15
    data_dir: Path = Path("data")

    def __post_init__(self) -> None:
        # --- generation model: never invented, never a placeholder ---
        if self.llm_model is not None:
            model = self.llm_model.strip()
            if not model:
                object.__setattr__(self, "llm_model", None)
            elif model.lower().startswith(_PLACEHOLDER_PREFIXES):
                raise ConfigurationError(
                    "RAG_LLM_MODEL is a documentation placeholder, not a real "
                    "model tag. Set it to the exact tag shown by `ollama list` "
                    "for a model installed on this machine."
                )
            else:
                object.__setattr__(self, "llm_model", model)

        for field_name in (
            "embed_model",
            "reranker_model",
            "runtime_provider",
            "environment",
            "bind_host",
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
            self, "ollama_url", _validate_url("ollama_url", self.ollama_url)
        )
        object.__setattr__(
            self, "qdrant_url", _validate_url("qdrant_url", self.qdrant_url)
        )
        object.__setattr__(self, "data_dir", Path(self.data_dir))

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
            "max_subquestions",
            "generation_slots",
            "ingestion_workers",
        ):
            _require_positive(field_name, getattr(self, field_name))
        for field_name in (
            "child_chunk_overlap",
            "offload_observation_seconds",
            "offload_cooldown_seconds",
            "offload_max_layer_step",
        ):
            _require_positive(field_name, getattr(self, field_name), allow_zero=True)

        if self.child_chunk_overlap >= self.child_chunk_size:
            raise ConfigurationError(
                "child_chunk_overlap must be smaller than child_chunk_size"
            )
        if self.parent_target_size < self.child_chunk_size:
            raise ConfigurationError("parent_target_size must be >= child_chunk_size")

    def require_llm_model(self) -> str:
        """Return the exact configured generation model tag or fail clearly."""
        if not self.llm_model:
            raise ConfigurationError(
                "No generation model configured. Set RAG_LLM_MODEL to the "
                "exact tag reported by `ollama list` on this machine; this "
                "application does not invent or default a model tag."
            )
        return self.llm_model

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

        # Target name RAG_OLLAMA_URL wins; legacy OLLAMA_HOST (used by
        # engine.py) is honoured as a fallback so existing local setups
        # keep working during migration.
        ollama_url = (
            get_str("RAG_OLLAMA_URL") or get_str("OLLAMA_HOST") or _DEFAULT_OLLAMA_URL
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
            llm_model=get_str("RAG_LLM_MODEL"),
            embed_model=get_str("RAG_EMBED_MODEL", "bge-m3") or "bge-m3",
            reranker_model=(
                get_str("RAG_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
                or "BAAI/bge-reranker-v2-m3"
            ),
            reranker_enabled=get_bool("RAG_RERANKER_ENABLED", True),
            runtime_provider=get_str("RAG_RUNTIME_PROVIDER", "ollama") or "ollama",
            execution_mode=execution_mode,
            environment=get_str("RAG_ENV", "development") or "development",
            bind_host=get_str("RAG_BIND_HOST", "127.0.0.1") or "127.0.0.1",
            api_port=get_int("RAG_API_PORT", 8000),
            ollama_url=ollama_url,
            qdrant_url=get_str("RAG_QDRANT_URL", _DEFAULT_QDRANT_URL)
            or _DEFAULT_QDRANT_URL,
            num_ctx=get_int("RAG_NUM_CTX", 8192),
            num_predict=get_int("RAG_NUM_PREDICT", 1024),
            temperature=get_float("RAG_TEMPERATURE", 0.1),
            child_chunk_size=get_int("RAG_CHILD_CHUNK_SIZE", 350),
            child_chunk_overlap=get_int("RAG_CHILD_CHUNK_OVERLAP", 50),
            parent_target_size=get_int("RAG_PARENT_TARGET_SIZE", 1200),
            dense_candidates=get_int("RAG_DENSE_CANDIDATES", 30),
            lexical_candidates=get_int("RAG_LEXICAL_CANDIDATES", 30),
            rerank_candidates=get_int("RAG_RERANK_CANDIDATES", 20),
            final_evidence_blocks=get_int("RAG_FINAL_EVIDENCE_BLOCKS", 6),
            evidence_token_budget=get_int("RAG_EVIDENCE_TOKEN_BUDGET", 4500),
            max_subquestions=get_int("RAG_MAX_SUBQUESTIONS", 3),
            generation_slots=get_int("RAG_GENERATION_SLOTS", 1),
            ingestion_workers=get_int("RAG_INGESTION_WORKERS", 1),
            offload_observation_seconds=get_int("RAG_OFFLOAD_OBSERVATION_SECONDS", 30),
            offload_cooldown_seconds=get_int("RAG_OFFLOAD_COOLDOWN_SECONDS", 120),
            offload_max_layer_step=get_int("RAG_OFFLOAD_MAX_LAYER_STEP", 2),
            offload_min_improvement=get_float("RAG_OFFLOAD_MIN_IMPROVEMENT", 0.15),
            data_dir=Path(get_str("RAG_DATA_DIR", "data") or "data"),
        )

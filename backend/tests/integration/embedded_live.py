"""Shared helpers for live embedded-runtime integration tests.

These tests require operator-supplied verified bundle artifacts
(``RAG_RUNTIME_BUNDLE_DIR``). When artifacts are absent they skip
with the explicit blocker codes — a skip is never verification.
Nothing here downloads or pulls anything.
"""

from __future__ import annotations

import pytest

from ragbot.config import Settings
from ragbot.providers.embedding import LocalEmbeddingProvider, build_embedding_provider
from ragbot.providers.llama_cpp import LlamaCppGenerationProvider
from ragbot.runtime.bundle import BundleValidation, validate_bundle
from ragbot.runtime.capabilities import LlamaCppAdapter
from ragbot.runtime.supervisor import (
    LaunchOptions,
    SidecarSupervisor,
    detect_cpu_threads,
)


def live_supervisor(
    settings: Settings, validation: BundleValidation
) -> SidecarSupervisor:
    manifest = validation.manifest
    assert manifest is not None  # generation_ok implies a parsed manifest
    bundle_root = settings.resolved_runtime_bundle_dir
    cpu_threads, _source = detect_cpu_threads(settings.cpu_threads)
    return SidecarSupervisor(
        executable=bundle_root / manifest.generation_runtime.executable_filename,
        model_path=bundle_root / manifest.generation_model.filename,
        model_id=manifest.generation_model.model_id,
        launch_options=LaunchOptions(
            context_tokens=settings.num_ctx,
            batch_size=settings.llama_batch_size,
            micro_batch_size=settings.llama_micro_batch_size,
            mmap_enabled=settings.llama_mmap_enabled,
            requested_gpu_layers=0,
            cpu_threads=cpu_threads,
        ),
        artifact_ok=validation.generation_ok,
        artifact_reasons=validation.generation.reasons,
        idle_unload_seconds=settings.llama_idle_unload_seconds,
        startup_timeout_seconds=settings.llama_startup_timeout_seconds,
        shutdown_timeout_seconds=settings.llama_shutdown_timeout_seconds,
        max_restart_attempts=settings.llama_max_restart_attempts,
    )


def require_generation_bundle(settings: Settings) -> BundleValidation:
    validation = validate_bundle(settings.resolved_runtime_bundle_dir)
    if not validation.generation_ok:
        reasons = "; ".join(validation.generation.reasons[:3])
        pytest.skip(f"MODEL_ARTIFACT_BLOCKED: {reasons or 'invalid generation bundle'}")
    return validation


def require_embedding_bundle(
    settings: Settings, validation: BundleValidation | None = None
) -> LocalEmbeddingProvider:
    provider = build_embedding_provider(settings, validation=validation)
    if not provider.artifact_ok:
        reasons = "; ".join(provider.artifact_reasons[:3])
        pytest.skip(
            f"EMBEDDING_ARTIFACT_BLOCKED: {reasons or 'invalid embedding bundle'}"
        )
    return provider


def build_live_generation(
    settings: Settings,
) -> tuple[SidecarSupervisor, LlamaCppGenerationProvider, LlamaCppAdapter]:
    validation = require_generation_bundle(settings)
    supervisor = live_supervisor(settings, validation)
    provider = LlamaCppGenerationProvider(supervisor, settings)
    manifest = validation.manifest
    adapter = LlamaCppAdapter(
        provider,
        supervisor,
        settings,
        runtime_version=manifest.generation_runtime.version if manifest else None,
    )
    return supervisor, provider, adapter

"""Offload profile identity, fingerprints, and construction (7B).

A profile's stable ID is a hash of its full identity: provider,
exact model, runtime version (or ``"unknown"``), kind, allowlisted
requested options, context/generation configuration, layer fields
(when reliably known), and the hardware/runtime fingerprint.
Changing the LLM, runtime, context, provider options, or relevant
hardware therefore produces a different profile — benchmark results
for the old identity stay attached to the old (now stale) profile
and are never silently carried over.

Requested ≠ observed: ``options`` are what was *requested*;
``observed_placement`` is recorded separately and stays ``None``
(unknown) unless a benchmark genuinely observed something. For
historical Ollama profiles it always stays unknown.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from ragbot.config import Settings
from ragbot.runtime.capabilities import InferenceProviderAdapter
from ragbot.runtime.telemetry import TelemetrySnapshot
from ragbot.storage.records import OffloadProfileRecord

# Persisted active/desired profile selection keys (settings kv store).
ACTIVE_PROFILE_KEY = "offload.active_profile_id"
ACTIVE_EXPERIMENTAL_KEY = "offload.active_profile_experimental"
DESIRED_PROFILE_KEY = "offload.desired_profile_id"
DESIRED_EXPERIMENTAL_KEY = "offload.desired_profile_experimental"

__all__ = [
    "ACTIVE_EXPERIMENTAL_KEY",
    "ACTIVE_PROFILE_KEY",
    "DESIRED_EXPERIMENTAL_KEY",
    "DESIRED_PROFILE_KEY",
    "ProfileSpec",
    "build_provider_default_spec",
    "fingerprint_from_snapshot",
    "hardware_fingerprint",
    "is_compatible",
    "profile_id_for",
]


def hardware_fingerprint(
    *,
    cpu_count: int | None,
    memory_total_bytes: int | None,
    gpu_status: str,
    gpu_name: str | None,
    gpu_count: int | None,
) -> str:
    """Canonical hardware/runtime identity string (stable per machine).

    Missing components are recorded as ``unknown`` — absence of GPU
    telemetry never fabricates a device identity.
    """

    def part(value: object) -> str:
        return "unknown" if value is None else str(value)

    return ";".join(
        [
            f"cpu={part(cpu_count)}",
            f"mem={part(memory_total_bytes)}",
            f"gpu_status={gpu_status}",
            f"gpu_name={part(gpu_name)}",
            f"gpu_count={part(gpu_count)}",
        ]
    )


def fingerprint_from_snapshot(snapshot: TelemetrySnapshot | None) -> str:
    """Hardware fingerprint from a telemetry snapshot (or lack of one)."""
    if snapshot is None:
        return hardware_fingerprint(
            cpu_count=None,
            memory_total_bytes=None,
            gpu_status="unknown",
            gpu_name=None,
            gpu_count=None,
        )
    gpu = snapshot.gpu
    return hardware_fingerprint(
        cpu_count=snapshot.cpu_count,
        memory_total_bytes=snapshot.memory_total_bytes,
        gpu_status=gpu.status,
        gpu_name=gpu.name,
        gpu_count=gpu.device_count,
    )


@dataclass(frozen=True)
class ProfileSpec:
    """Everything needed to persist one profile identity."""

    profile_id: str
    provider: str
    model: str
    kind: str
    options: dict[str, Any]
    num_ctx: int
    num_predict: int
    total_layers: int | None
    requested_gpu_layers: int | None
    hardware_fingerprint: str
    runtime_version: str | None

    def upsert_kwargs(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "provider": self.provider,
            "model": self.model,
            "kind": self.kind,
            "options": self.options,
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
            "total_layers": self.total_layers,
            "requested_gpu_layers": self.requested_gpu_layers,
            "hardware_fingerprint": self.hardware_fingerprint,
            "runtime_version": self.runtime_version,
        }


def profile_id_for(
    *,
    provider: str,
    model: str,
    runtime_version: str | None,
    kind: str,
    options: dict[str, Any],
    num_ctx: int,
    num_predict: int,
    total_layers: int | None,
    requested_gpu_layers: int | None,
    fingerprint: str,
) -> str:
    """Deterministic stable profile ID from full identity."""
    identity = {
        "provider": provider,
        "model": model,
        "runtime_version": runtime_version or "unknown",
        "kind": kind,
        "options": options,
        "num_ctx": num_ctx,
        "num_predict": num_predict,
        "total_layers": total_layers,
        "requested_gpu_layers": requested_gpu_layers,
        "hardware_fingerprint": fingerprint,
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return f"profile-{digest[:16]}"


def build_embedded_default_spec(
    adapter: InferenceProviderAdapter,
    settings: Settings,
    fingerprint: str,
    *,
    runtime_version: str | None,
) -> ProfileSpec:
    """The default embedded CPU profile for the current configuration.

    Kind ``cpu_requested`` with requested GPU layers 0; options are
    empty (settings-derived at request time); layer fields come only
    from reliable adapter metadata (``None``) — never assumed.
    """
    model = adapter.configured_model()
    if model is None:
        raise ValueError(
            "generation model artifact is not configured: supply a "
            "verified embedded bundle (MODEL_ARTIFACT_BLOCKED)"
        )
    options: dict[str, Any] = {}
    total_layers = adapter.reliable_layer_count(model)
    profile_id = profile_id_for(
        provider=adapter.provider_id,
        model=model,
        runtime_version=runtime_version,
        kind="cpu_requested",
        options=options,
        num_ctx=settings.num_ctx,
        num_predict=settings.num_predict,
        total_layers=total_layers,
        requested_gpu_layers=0,
        fingerprint=fingerprint,
    )
    return ProfileSpec(
        profile_id=profile_id,
        provider=adapter.provider_id,
        model=model,
        kind="cpu_requested",
        options=options,
        num_ctx=settings.num_ctx,
        num_predict=settings.num_predict,
        total_layers=total_layers,
        requested_gpu_layers=0,
        hardware_fingerprint=fingerprint,
        runtime_version=runtime_version,
    )


# Backwards-compatible name for earlier internal callers.
build_provider_default_spec = build_embedded_default_spec


def is_compatible(
    profile: OffloadProfileRecord,
    *,
    provider: str,
    model: str | None,
    runtime_version: str | None,
    num_ctx: int,
    num_predict: int,
    fingerprint: str,
) -> bool:
    """True when the profile identity matches the current runtime.

    Runtime-version rule: unknown current version matches only an
    unknown stored version (conservative — a version change or an
    unverifiable runtime both stale previously verified results).
    """
    if profile.provider != provider:
        return False
    if model is not None and profile.model != model:
        return False
    if (profile.runtime_version or "unknown") != (runtime_version or "unknown"):
        return False
    if profile.num_ctx != num_ctx or profile.num_predict != num_predict:
        return False
    return profile.hardware_fingerprint == fingerprint

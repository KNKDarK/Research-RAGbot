"""Provider capability contract + embedded llama.cpp adapter.

The contract distinguishes *requested* configuration from *observed*
placement. The embedded adapter launches its own ``llama-server``
sidecar, so GPU layers are genuinely *requestable* at launch
(``--n-gpu-layers``), but observed placement stays unknown and no
setting is ever advertised as verified acceleration. The default
CPU profile requests 0 GPU layers. Profile transitions restart the
owned sidecar at the idle/admission barrier — never mid-request.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ragbot.config import Settings
from ragbot.providers.base import GenerationChunk
from ragbot.providers.llama_cpp import LlamaCppGenerationProvider
from ragbot.runtime.supervisor import SidecarSupervisor
from ragbot.storage.records import OffloadProfileRecord

__all__ = [
    "InferenceProviderAdapter",
    "LlamaCppAdapter",
    "ProviderCapabilities",
    "UnsupportedProfileError",
]

logger = logging.getLogger("ragbot.runtime.capabilities")


class UnsupportedProfileError(RuntimeError):
    """The adapter cannot honestly apply this profile. Bounded reason."""


@dataclass(frozen=True)
class ProviderCapabilities:
    """What an inference provider can actually control (Phase 7B).

    ``explicit_layer_control`` is ``"supported" | "unsupported" |
    "unknown"``; anything but ``"supported"`` means no explicit
    GPU-layer profile may be constructed for this provider.
    """

    provider: str
    placement_management: str  # provider_managed | explicit | unknown
    explicit_generation_options: bool  # allowlisted per-request options
    gpu_layer_request: bool  # can request GPU layers at all
    explicit_layer_control: str  # supported | unsupported | unknown
    placement_inspection: bool  # can observe actual layer placement
    apply_boundary: str  # request | model_load | none | unknown
    model_reload: bool  # explicit reload operation exists
    model_catalog: bool  # exact installed-model verification possible
    layer_count_metadata: bool  # reliable total layer count available
    allowlisted_options: tuple[str, ...]
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "placement_management": self.placement_management,
            "explicit_generation_options": self.explicit_generation_options,
            "gpu_layer_request": self.gpu_layer_request,
            "explicit_layer_control": self.explicit_layer_control,
            "placement_inspection": self.placement_inspection,
            "apply_boundary": self.apply_boundary,
            "model_reload": self.model_reload,
            "model_catalog": self.model_catalog,
            "layer_count_metadata": self.layer_count_metadata,
            "allowlisted_options": list(self.allowlisted_options),
            "detail": self.detail,
        }


@runtime_checkable
class InferenceProviderAdapter(Protocol):
    """The surface Phase 7B needs from an inference provider.

    ``production`` adapters may create ``verified`` benchmark claims;
    fake/test adapters must set it ``False`` so mechanics tests can
    never mint production hardware-verification claims.
    """

    provider_id: str
    production: bool

    def capabilities(self) -> ProviderCapabilities: ...

    def configured_model(self) -> str | None:
        """Exact configured generation model tag, or None if unset."""
        ...

    def model_catalog(self) -> list[str] | None:
        """Installed exact model tags, or None when unverifiable."""
        ...

    def runtime_version(self) -> str | None:
        """Provider runtime version string, or None when unavailable."""
        ...

    def reliable_layer_count(self, model: str) -> int | None:
        """Total model layers ONLY from reliable provider metadata."""
        ...

    def apply_profile(self, profile: OffloadProfileRecord) -> dict[str, Any]:
        """Apply a profile's requested options at a safe boundary.

        Returns the effective requested-options summary now in force.
        Raises :class:`UnsupportedProfileError` when the profile kind
        or options cannot be honestly represented by this provider.
        """
        ...

    def reset_profile_options(self) -> dict[str, Any]:
        """Restore settings-derived (no-profile) requested options."""
        ...

    def generate_stream(self, prompt: str) -> Iterator[GenerationChunk]: ...


class LlamaCppAdapter:
    """Phase 7B/embedded adapter over the app-owned llama.cpp sidecar.

    Honestly representable kinds: ``provider_default`` (settings-derived
    options), ``cpu_requested`` (explicit CPU profile, GPU layers 0),
    and ``explicit_gpu_layers`` (operator-requested layer count applied
    by a sidecar restart at the idle barrier). ``provider_managed_gpu``
    is rejected — placement here is requested, never provider-managed
    or silently remapped. Observed placement remains unknown.
    """

    provider_id = "embedded_llamacpp"
    production = True

    _SUPPORTED_KINDS = frozenset(
        {"provider_default", "cpu_requested", "explicit_gpu_layers"}
    )

    def __init__(
        self,
        provider: LlamaCppGenerationProvider,
        supervisor: SidecarSupervisor,
        settings: Settings,
        *,
        runtime_version: str | None = None,
    ) -> None:
        self._provider = provider
        self._supervisor = supervisor
        self._settings = settings
        self._runtime_version = runtime_version

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider=self.provider_id,
            placement_management="explicit",
            explicit_generation_options=True,
            gpu_layer_request=True,
            explicit_layer_control="supported",
            placement_inspection=False,
            apply_boundary="restart",
            model_reload=True,
            model_catalog=True,
            layer_count_metadata=False,
            allowlisted_options=(
                "num_ctx",
                "num_predict",
                "temperature",
                "batch_size",
                "micro_batch_size",
                "n_gpu_layers",
                "mmap",
            ),
            detail=(
                "App-owned llama-server sidecar: GPU layers are requested "
                "at launch (default CPU profile requests 0) and applied "
                "by restart at the idle barrier. Requested settings are "
                "never reported as observed placement, and no numeric "
                "GPU-layer setting is advertised as verified acceleration."
            ),
        )

    def configured_model(self) -> str | None:
        return self._supervisor.model_id

    def model_catalog(self) -> list[str] | None:
        model = self._supervisor.model_id
        if model is None or not self._supervisor.artifact_ok:
            return None
        return [model]

    def runtime_version(self) -> str | None:
        return self._runtime_version

    def reliable_layer_count(self, model: str) -> int | None:
        # No trustworthy total-layer metadata is claimed, even though
        # the GGUF header could be parsed; never guess from size.
        return None

    def apply_profile(self, profile: OffloadProfileRecord) -> dict[str, Any]:
        if profile.provider != self.provider_id:
            raise UnsupportedProfileError(
                f"profile provider {profile.provider!r} does not match "
                f"adapter {self.provider_id!r}"
            )
        if profile.kind not in self._SUPPORTED_KINDS:
            raise UnsupportedProfileError(
                f"profile kind {profile.kind!r} is unsupported for provider "
                f"'embedded_llamacpp': placement is explicitly requested, "
                f"never provider-managed; use a cpu_requested or "
                f"explicit_gpu_layers profile"
            )
        for key in profile.options:
            if key not in LlamaCppGenerationProvider.PROFILE_OPTION_KEYS:
                raise UnsupportedProfileError(
                    f"profile option {key!r} is not allowlisted for provider "
                    f"'embedded_llamacpp'"
                )
        if profile.kind == "cpu_requested":
            gpu_layers = profile.options.get("n_gpu_layers", 0)
            if gpu_layers != 0:
                raise UnsupportedProfileError(
                    "cpu_requested profiles must request 0 GPU layers; "
                    "use explicit_gpu_layers for a nonzero request"
                )
        try:
            effective = self._provider.set_profile_options(profile.options)
        except (TypeError, ValueError) as exc:
            raise UnsupportedProfileError(str(exc)) from exc
        desired = self._provider.desired_launch_options()
        if self._supervisor.launch_options != desired:
            # Idle-barrier restart (coordinator guarantees no active
            # generation); raises SupervisorError on failure, which the
            # coordinator treats as a failed transition with rollback.
            self._supervisor.restart_with_options(desired)
        return effective

    def reset_profile_options(self) -> dict[str, Any]:
        effective = self._provider.set_profile_options({})
        desired = self._provider.desired_launch_options()
        if self._supervisor.launch_options != desired:
            self._supervisor.restart_with_options(desired)
        return effective

    def generate_stream(self, prompt: str) -> Iterator[GenerationChunk]:
        return self._provider.generate_stream(prompt)

    @property
    def provider(self) -> LlamaCppGenerationProvider:
        return self._provider

    @property
    def supervisor(self) -> SidecarSupervisor:
        return self._supervisor

"""Provider capability contract + Ollama adapter (Phase 7B).

The contract distinguishes *requested* configuration from *observed*
placement. Conservative defaults everywhere: capabilities are
``unknown``/provider-managed unless the actual adapter verifies
support. GPU detection (Phase 7A telemetry) is never consulted here
and never implies offload control; ``/api/ps`` / ``size_vram`` are
never interpreted as a layer count or CPU/GPU split.

Ollama reality (documented, enforced by tests): placement is
provider-managed. Deterministic arbitrary layer counts are **not**
supported safely — there is no reliably observable layer placement
and no trustworthy total-layer metadata — so
``explicit_layer_control="unsupported"`` and no ``num_gpu``-style
option is ever sent. The only profiles the Ollama adapter can
honestly apply are ``provider_default`` (settings-derived,
allowlisted generation options applied per request).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ragbot.config import Settings
from ragbot.providers.base import GenerationChunk
from ragbot.providers.ollama import OllamaClient, OllamaError
from ragbot.storage.records import OffloadProfileRecord

__all__ = [
    "InferenceProviderAdapter",
    "OllamaAdapter",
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


class OllamaAdapter:
    """Phase 7B adapter over the existing :class:`OllamaClient`.

    Supports exactly one profile kind honestly: ``provider_default``.
    CPU-requested and explicit-layer profiles are rejected with an
    actionable unsupported error (never silently mapped to default),
    and no layer option is ever sent to Ollama.
    """

    provider_id = "ollama"
    production = True

    def __init__(
        self,
        client: OllamaClient,
        settings: Settings,
        *,
        probe_client: OllamaClient | None = None,
    ) -> None:
        self._client = client
        self._settings = settings
        # Short-timeout client for catalog/version probes so a hung
        # server can never stall startup or CLI inspection for the
        # full generation timeout.
        self._probe_client = probe_client or client

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider=self.provider_id,
            placement_management="provider_managed",
            explicit_generation_options=True,
            gpu_layer_request=False,
            explicit_layer_control="unsupported",
            placement_inspection=False,
            apply_boundary="request",
            model_reload=False,
            model_catalog=True,
            layer_count_metadata=False,
            allowlisted_options=("num_ctx", "num_predict", "temperature"),
            detail=(
                "Ollama manages model placement internally; deterministic "
                "layer counts are not supported or verifiable. Profile "
                "options are allowlisted generation options reported as "
                "requested configuration only, never observed placement."
            ),
        )

    def configured_model(self) -> str | None:
        model = (self._settings.llm_model or "").strip()
        return model or None

    def model_catalog(self) -> list[str] | None:
        try:
            return self._probe_client.list_models()
        except OllamaError:
            logger.info("ollama model catalog unavailable for inspection")
            return None

    def runtime_version(self) -> str | None:
        try:
            return self._probe_client.version()
        except OllamaError:
            return None

    def reliable_layer_count(self, model: str) -> int | None:
        # Ollama's API does not expose a trustworthy total layer
        # count for our purposes; never guess (e.g. from size).
        return None

    def apply_profile(self, profile: OffloadProfileRecord) -> dict[str, Any]:
        if profile.provider != self.provider_id:
            raise UnsupportedProfileError(
                f"profile provider {profile.provider!r} does not match "
                f"adapter {self.provider_id!r}"
            )
        if profile.kind != "provider_default":
            raise UnsupportedProfileError(
                f"profile kind {profile.kind!r} is unsupported for provider "
                f"'ollama': explicit layer control is unsupported and CPU "
                f"placement cannot be requested or verified through this "
                f"adapter; use a provider_default profile"
            )
        for key in profile.options:
            if key not in OllamaClient.PROFILE_OPTION_KEYS:
                raise UnsupportedProfileError(
                    f"profile option {key!r} is not allowlisted for provider 'ollama'"
                )
        try:
            return self._client.set_profile_options(profile.options)
        except (TypeError, ValueError) as exc:
            raise UnsupportedProfileError(str(exc)) from exc

    def reset_profile_options(self) -> dict[str, Any]:
        return self._client.set_profile_options({})

    def generate_stream(self, prompt: str) -> Iterator[GenerationChunk]:
        return self._client.generate_stream(prompt)

    @property
    def client(self) -> OllamaClient:
        return self._client

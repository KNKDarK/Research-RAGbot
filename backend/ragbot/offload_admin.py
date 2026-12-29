"""Administrative CLI for manual offload profiles (Phase 7B).

Usage:
    python -m ragbot.offload_admin capabilities
    python -m ragbot.offload_admin profiles
    python -m ragbot.offload_admin status
    python -m ragbot.offload_admin benchmark --profile <id|default> \\
        --allow-model-inference [--runs N] [--warmup N]
    python -m ragbot.offload_admin activate --profile <id> \\
        [--experimental] [--wait-seconds N]

Safety: capabilities/profiles/status are read-only and never load a
model. Benchmarking is explicit opt-in with a fixed synthetic
workload (never user content), never pulls models, coordinates
background deferral via the interactive lease, and never activates
the benchmarked profile. Activation records operator intent; the
API applies it atomically at the next idle request boundary.
Autonomous selection does not exist (Phase 7C).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from typing import Any

from ragbot.config import Settings
from ragbot.providers.llama_cpp import LlamaCppGenerationProvider
from ragbot.runtime.benchmark import BenchmarkEngine
from ragbot.runtime.bundle import validate_bundle
from ragbot.runtime.capabilities import InferenceProviderAdapter, LlamaCppAdapter
from ragbot.runtime.leases import InteractiveLeaseManager, LeaseBackgroundGate
from ragbot.runtime.profiles import (
    ACTIVE_EXPERIMENTAL_KEY,
    ACTIVE_PROFILE_KEY,
    DESIRED_EXPERIMENTAL_KEY,
    DESIRED_PROFILE_KEY,
    build_provider_default_spec,
    fingerprint_from_snapshot,
    is_compatible,
)
from ragbot.runtime.supervisor import (
    LaunchOptions,
    SidecarSupervisor,
    detect_cpu_threads,
)
from ragbot.runtime.telemetry import (
    NvidiaSmiGpuCollector,
    SystemTelemetryCollector,
    TelemetryService,
)
from ragbot.storage.catalog import SettingsRepository
from ragbot.storage.database import Database
from ragbot.storage.offload_profiles import OffloadProfileRepository
from ragbot.storage.records import OffloadProfileRecord
from ragbot.storage.runtime_leases import RuntimeLeaseRepository

logger = logging.getLogger("ragbot.offload_admin")


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _error(message: str) -> int:
    _emit({"error": message})
    return 1


def _build_runtime(settings: Settings) -> tuple[LlamaCppAdapter, SidecarSupervisor]:
    """Validate the bundle once and assemble supervisor/provider/adapter.

    Read-only commands never start the sidecar; benchmarking starts
    it through the provider's activity lease and the CLI stops it on
    exit. Nothing here downloads or polls an external service.
    """
    bundle_root = settings.resolved_runtime_bundle_dir
    validation = validate_bundle(bundle_root)
    manifest = validation.manifest
    cpu_threads, _source = detect_cpu_threads(settings.cpu_threads)
    supervisor = SidecarSupervisor(
        executable=(
            bundle_root / manifest.generation_runtime.executable_filename
            if manifest is not None
            else bundle_root / "llama-server"
        ),
        model_path=(
            bundle_root / manifest.generation_model.filename
            if manifest is not None
            else bundle_root / "model.gguf"
        ),
        model_id=manifest.generation_model.model_id if manifest is not None else None,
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
    provider = LlamaCppGenerationProvider(supervisor, settings)
    adapter = LlamaCppAdapter(
        provider,
        supervisor,
        settings,
        runtime_version=(
            manifest.generation_runtime.version if manifest is not None else None
        ),
    )
    return adapter, supervisor


def _build_adapter(settings: Settings) -> LlamaCppAdapter:
    return _build_runtime(settings)[0]


def _telemetry(settings: Settings) -> TelemetryService:
    return TelemetryService(
        SystemTelemetryCollector(),
        gpu_collector=(
            NvidiaSmiGpuCollector() if settings.runtime_gpu_inspection_enabled else None
        ),
        enabled=True,
        history_size=4,
        min_interval_seconds=settings.runtime_telemetry_interval_seconds,
    )


def _current_identity(
    settings: Settings, adapter: InferenceProviderAdapter, telemetry: TelemetryService
) -> tuple[str, str | None]:
    snapshot = telemetry.collect(force=True)
    return fingerprint_from_snapshot(snapshot), adapter.runtime_version()


def _profile_payload(profile: OffloadProfileRecord) -> dict[str, Any]:
    return {
        "id": profile.id,
        "provider": profile.provider,
        "model": profile.model,
        "kind": profile.kind,
        "options": profile.options,
        "num_ctx": profile.num_ctx,
        "num_predict": profile.num_predict,
        "total_layers": profile.total_layers,
        "requested_gpu_layers": profile.requested_gpu_layers,
        "observed_placement": profile.observed_placement,
        "state": profile.state,
        "failure_reason": profile.failure_reason,
        "runtime_version": profile.runtime_version,
        "last_benchmark_at": profile.last_benchmark_at,
        "benchmark_summary": profile.benchmark_summary,
    }


# -- commands --------------------------------------------------------------------


def _cmd_capabilities(adapter: InferenceProviderAdapter) -> int:
    _emit({"capabilities": adapter.capabilities().to_dict()})
    return 0


def _cmd_profiles(repo: OffloadProfileRepository) -> int:
    _emit({"profiles": [_profile_payload(p) for p in repo.list_profiles()]})
    return 0


def _cmd_status(
    settings: Settings,
    database: Database,
    adapter: InferenceProviderAdapter,
    repo: OffloadProfileRepository,
) -> int:
    kv = SettingsRepository(database)
    profiles = repo.list_profiles()
    latest: Any = None
    for profile in profiles:
        run = repo.latest_run(profile.id)
        if run is not None and (
            latest is None or run.recorded_at > latest["recorded_at"]
        ):
            latest = {
                "profile_id": run.profile_id,
                "recorded_at": run.recorded_at,
                "outcome": run.outcome,
                "total_ms": run.total_ms,
                "failure_reason": run.failure_reason,
            }
    _emit(
        {
            "capabilities": adapter.capabilities().to_dict(),
            "profiles_total": len(profiles),
            "profiles_verified": sum(1 for p in profiles if p.state == "verified"),
            "active_profile_id": kv.get(ACTIVE_PROFILE_KEY),
            "active_experimental": bool(kv.get(ACTIVE_EXPERIMENTAL_KEY, False)),
            "desired_profile_id": kv.get(DESIRED_PROFILE_KEY),
            "desired_experimental": bool(kv.get(DESIRED_EXPERIMENTAL_KEY, False)),
            "last_benchmark": latest,
            "embedded_runtime": (
                adapter.supervisor.diagnostics()  # type: ignore[attr-defined]
                if getattr(adapter, "supervisor", None) is not None
                else None
            ),
            "autonomous_controller": "not_implemented",
            "autonomous_offload": "not_implemented",
        }
    )
    return 0


def _resolve_benchmark_profile(
    settings: Settings,
    adapter: InferenceProviderAdapter,
    repo: OffloadProfileRepository,
    telemetry: TelemetryService,
    selector: str,
) -> OffloadProfileRecord | int:
    fingerprint, version = _current_identity(settings, adapter, telemetry)
    if selector == "default":
        spec = build_provider_default_spec(
            adapter, settings, fingerprint, runtime_version=version
        )
        return repo.upsert_profile(**spec.upsert_kwargs())
    profile = repo.get_profile(selector)
    if profile is None:
        return _error(f"unknown profile id: {selector}")
    if not is_compatible(
        profile,
        provider=adapter.provider_id,
        model=adapter.configured_model(),
        runtime_version=version,
        num_ctx=settings.num_ctx,
        num_predict=settings.num_predict,
        fingerprint=fingerprint,
    ):
        repo.update_state(
            profile.id,
            "stale",
            failure_reason="identity mismatch at benchmark start",
        )
        return _error(
            "profile is stale (model/runtime/context/hardware changed); "
            "refusing to benchmark it"
        )
    return profile


def _wait_for_idle(settings: Settings, database: Database) -> bool:
    """Bounded wait until no other interactive lease is active."""
    gate = LeaseBackgroundGate(RuntimeLeaseRepository(database))
    deadline = time.monotonic() + settings.profile_transition_wait_seconds
    while gate.background_deferred():
        if time.monotonic() >= deadline:
            return False
        time.sleep(settings.background_poll_interval_seconds)
    return True


def _cmd_benchmark(
    settings: Settings,
    database: Database,
    adapter: InferenceProviderAdapter,
    repo: OffloadProfileRepository,
    telemetry: TelemetryService,
    *,
    selector: str,
    allow_inference: bool,
    runs: int,
    warmup: int,
) -> int:
    if not allow_inference:
        _emit(
            {
                "error": (
                    "benchmarking requires explicit opt-in: pass "
                    "--allow-model-inference (it runs real model inference)"
                )
            }
        )
        return 2

    profile = _resolve_benchmark_profile(settings, adapter, repo, telemetry, selector)
    if isinstance(profile, int):
        return profile

    # Never pull: require the exact configured model to be installed.
    model = adapter.configured_model()
    if model is None:
        return _error(
            "generation model artifact blocked: MODEL_ARTIFACT_BLOCKED "
            "(supply a verified embedded bundle)"
        )
    catalog = adapter.model_catalog()
    if catalog is None:
        return _error(
            "cannot verify installed models (provider unreachable); "
            "refusing to benchmark"
        )
    if model not in catalog:
        return _error(f"model {model!r} is not installed locally; refusing to pull it")

    # Coordinate through the interactive lease: wait boundedly for
    # foreground idleness, then hold our own lease during the run.
    if not _wait_for_idle(settings, database):
        return _error(
            "runtime stayed busy (active generation/lease) beyond the "
            "bounded wait; benchmark aborted without inference"
        )
    lease_repo = RuntimeLeaseRepository(database)
    lease_manager = InteractiveLeaseManager(lease_repo, settings)
    lease = lease_manager.acquire(f"benchmark:{profile.id}", owner="offload-benchmark")
    if lease is None:
        return _error("could not acquire the coordination lease; benchmark aborted")
    try:
        others = [row for row in lease_repo.list_active() if row.id != lease.lease_id]
        if others:
            return _error(
                "foreground generation became active during setup; "
                "benchmark aborted without inference"
            )

        kv = SettingsRepository(database)
        baseline_total_ms: float | None = None
        baseline_profile_id: str | None = None
        active_id = kv.get(ACTIVE_PROFILE_KEY)
        if isinstance(active_id, str) and active_id != profile.id:
            active = repo.get_profile(active_id)
            if active is not None and active.state == "verified":
                summary = active.benchmark_summary or {}
                candidate = summary.get("total_ms_median")
                if isinstance(candidate, (int, float)) and not isinstance(
                    candidate, bool
                ):
                    baseline_total_ms = float(candidate)
                    baseline_profile_id = active.id

        engine = BenchmarkEngine(
            adapter,
            repo,
            settings,
            telemetry=telemetry,
            record_verification=adapter.production,
        )
        result = engine.run_benchmark(
            profile,
            warmup_runs=warmup,
            measured_runs=runs,
            baseline_total_ms=baseline_total_ms,
            baseline_profile_id=baseline_profile_id,
        )
        _emit(
            {
                "profile_id": profile.id,
                "outcome": result.outcome,
                "failure_reason": result.failure_reason,
                "summary": result.summary,
                "activated": False,
            }
        )
        return 0 if result.outcome in {"verified", "not_beneficial"} else 1
    finally:
        lease.release()


def _cmd_activate(
    database: Database,
    repo: OffloadProfileRepository,
    *,
    profile_id: str,
    experimental: bool,
    wait_seconds: float,
) -> int:
    profile = repo.get_profile(profile_id)
    if profile is None:
        return _error(f"unknown profile id: {profile_id}")
    if profile.state == "stale":
        return _error(
            "profile is stale; re-run a benchmark to create a current profile"
        )
    is_experimental = experimental and profile.state != "verified"
    if profile.state != "verified" and not experimental:
        return _error(
            "profile is not verified; run a benchmark first or pass "
            "--experimental to activate it as experimental (not eligible "
            "for automatic selection)"
        )
    kv = SettingsRepository(database)
    kv.set(DESIRED_PROFILE_KEY, profile.id)
    kv.set(DESIRED_EXPERIMENTAL_KEY, is_experimental)
    if wait_seconds <= 0:
        _emit(
            {
                "profile_id": profile.id,
                "experimental": is_experimental,
                "state": "recorded_pending_idle_application",
            }
        )
        return 0
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if kv.get(ACTIVE_PROFILE_KEY) == profile.id:
            _emit(
                {
                    "profile_id": profile.id,
                    "experimental": is_experimental,
                    "state": "applied",
                }
            )
            return 0
        if kv.get(DESIRED_PROFILE_KEY) != profile.id:
            break
        time.sleep(0.1)
    if kv.get(ACTIVE_PROFILE_KEY) == profile.id:
        _emit(
            {
                "profile_id": profile.id,
                "experimental": is_experimental,
                "state": "applied",
            }
        )
        return 0
    if kv.get(DESIRED_PROFILE_KEY) == profile.id:
        _emit(
            {
                "profile_id": profile.id,
                "experimental": is_experimental,
                "state": "recorded_pending_idle_application",
            }
        )
        return 0
    return _error(
        "activation intent was cleared without applying (see API "
        "diagnostics transition.last_error)"
    )


# -- entry point -------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragbot.offload_admin")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("capabilities", help="print provider capabilities (read-only)")
    sub.add_parser("profiles", help="list offload profiles (read-only)")
    sub.add_parser("status", help="print offload status (read-only)")
    bench = sub.add_parser(
        "benchmark", help="run an explicit opt-in benchmark (never activates)"
    )
    bench.add_argument("--profile", required=True, help="profile id or 'default'")
    bench.add_argument(
        "--allow-model-inference",
        action="store_true",
        help="explicit opt-in to run real model inference",
    )
    bench.add_argument("--runs", type=int, default=3, help="measured runs (1..10)")
    bench.add_argument("--warmup", type=int, default=1, help="warmup runs (0..3)")
    act = sub.add_parser(
        "activate", help="record activation intent (applied at idle boundary)"
    )
    act.add_argument("--profile", required=True, help="profile id to activate")
    act.add_argument(
        "--experimental",
        action="store_true",
        help="activate an unverified profile experimentally",
    )
    act.add_argument(
        "--wait-seconds",
        type=float,
        default=0.0,
        help="optionally poll until the API applies the profile",
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    adapter: InferenceProviderAdapter | None = None,
    settings: Settings | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    resolved = settings if settings is not None else Settings.from_env()
    logging.basicConfig(
        level=resolved.log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stdout,
    )
    database = Database(resolved.resolved_database_path)
    database.initialize(
        files_dir=resolved.resolved_files_dir,
        runtime_dir=resolved.resolved_runtime_dir,
    )
    supervisor: SidecarSupervisor | None = None
    resolved_adapter: InferenceProviderAdapter
    if adapter is None:
        resolved_adapter, supervisor = _build_runtime(resolved)
    else:
        resolved_adapter = adapter
    repo = OffloadProfileRepository(database)
    try:
        return _dispatch(args, resolved, database, resolved_adapter, repo)
    finally:
        if supervisor is not None:
            supervisor.stop()


def _dispatch(
    args: argparse.Namespace,
    resolved: Settings,
    database: Database,
    resolved_adapter: InferenceProviderAdapter,
    repo: OffloadProfileRepository,
) -> int:

    if args.command == "capabilities":
        return _cmd_capabilities(resolved_adapter)
    if args.command == "profiles":
        return _cmd_profiles(repo)
    if args.command == "status":
        return _cmd_status(resolved, database, resolved_adapter, repo)
    if args.command == "benchmark":
        return _cmd_benchmark(
            resolved,
            database,
            resolved_adapter,
            repo,
            _telemetry(resolved),
            selector=args.profile,
            allow_inference=args.allow_model_inference,
            runs=args.runs,
            warmup=args.warmup,
        )
    if args.command == "activate":
        return _cmd_activate(
            database,
            repo,
            profile_id=args.profile,
            experimental=args.experimental,
            wait_seconds=args.wait_seconds,
        )
    return 2  # pragma: no cover - argparse enforces the command set


if __name__ == "__main__":
    raise SystemExit(main())

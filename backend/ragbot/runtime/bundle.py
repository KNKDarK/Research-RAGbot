"""Embedded bundle manifest and artifact validation (migration §1).

The app-managed bundle is an offline directory containing
``bundle-manifest.json`` plus hash-pinned generation/embedding
artifacts. Nothing here invents a production bundle: model identity,
revisions, sizes, and digests come only from a manifest an operator
supplies. Validation is strict and side-effect free (no network, no
writes, no downloads) and reports generation and embedding sections
independently with the explicit blockers
``MODEL_ARTIFACT_BLOCKED`` / ``EMBEDDING_ARTIFACT_BLOCKED``.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "EMBEDDING_BLOCKED",
    "MANIFEST_FILENAME",
    "MODEL_BLOCKED",
    "ArtifactSpec",
    "BundleManifest",
    "BundleManifestError",
    "BundleValidation",
    "DefaultProfileSpec",
    "EmbeddingSpec",
    "GenerationModelSpec",
    "GenerationRuntimeSpec",
    "LicenseInfo",
    "NativeLibrarySpec",
    "SectionResult",
    "bundle_generation_identity",
    "current_platform_id",
    "load_manifest",
    "validate_bundle",
]

MANIFEST_FILENAME = "bundle-manifest.json"
SCHEMA_VERSION = 1
MODEL_BLOCKED = "MODEL_ARTIFACT_BLOCKED"
EMBEDDING_BLOCKED = "EMBEDDING_ARTIFACT_BLOCKED"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{7,64}$")
_VERSION_TAG_RE = re.compile(r"^v?\d+\.\d+(?:\.\d+)?(?:[-+.][0-9A-Za-z.-]+)?$")
_MUTABLE_REVISIONS = {"latest", "main", "master", "head", "dev", "stable", "current"}
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class BundleManifestError(ValueError):
    """Manifest is missing/malformed; ``reasons`` are bounded strings."""

    def __init__(self, reasons: tuple[str, ...]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = reasons


@dataclass(frozen=True)
class LicenseInfo:
    name: str
    redistribution: bool


@dataclass(frozen=True)
class ArtifactSpec:
    filename: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class GenerationModelSpec:
    model_id: str
    publisher: str
    upstream_source: str
    revision: str
    architecture: str
    parameter_count: int
    quantization: str
    filename: str
    size_bytes: int
    sha256: str
    license: LicenseInfo


@dataclass(frozen=True)
class NativeLibrarySpec:
    filename: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class GenerationRuntimeSpec:
    name: str
    executable_filename: str
    version: str
    api_compatibility: str
    size_bytes: int
    sha256: str
    platform: str
    architecture: str
    native_libraries: tuple[NativeLibrarySpec, ...]
    license: LicenseInfo


@dataclass(frozen=True)
class EmbeddingSpec:
    provider_identity: str
    runtime_version: str
    model_id: str
    revision: str
    model_relative_dir: str
    artifacts: tuple[ArtifactSpec, ...]
    dimension: int
    pooling: str
    preprocessing: str
    truncation_policy: str
    max_input_tokens: int
    normalization: str
    preprocessing_version: str
    max_batch_size: int
    license: LicenseInfo


@dataclass(frozen=True)
class DefaultProfileSpec:
    context_tokens: int
    max_output_tokens: int
    temperature: float
    generation_slots: int
    batch_size: int
    micro_batch_size: int
    mmap_enabled: bool
    mlock_enabled: bool
    requested_gpu_layers: int
    idle_unload_seconds: float

    def diagnostics_dict(self) -> dict[str, object]:
        return {
            "context_tokens": self.context_tokens,
            "max_output_tokens": self.max_output_tokens,
            "temperature": self.temperature,
            "generation_slots": self.generation_slots,
            "batch_size": self.batch_size,
            "micro_batch_size": self.micro_batch_size,
            "mmap_enabled": self.mmap_enabled,
            "mlock_enabled": self.mlock_enabled,
            "requested_gpu_layers": self.requested_gpu_layers,
            "idle_unload_seconds": self.idle_unload_seconds,
        }


@dataclass(frozen=True)
class BundleManifest:
    schema_version: int
    bundle_format_version: int
    app_compatibility_version: str
    supported_platforms: tuple[str, ...]
    generation_model: GenerationModelSpec
    generation_runtime: GenerationRuntimeSpec
    embedding: EmbeddingSpec
    default_profile: DefaultProfileSpec


@dataclass(frozen=True)
class SectionResult:
    ok: bool
    code: str | None
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "status": "ready" if self.ok else "blocked",
            "code": self.code,
            "reasons": list(self.reasons[:8]),
        }


@dataclass(frozen=True)
class BundleValidation:
    manifest: BundleManifest | None
    generation: SectionResult
    embedding: SectionResult
    manifest_reasons: tuple[str, ...] = ()

    @property
    def generation_ok(self) -> bool:
        return self.generation.ok

    @property
    def embedding_ok(self) -> bool:
        return self.embedding.ok

    def to_diagnostics(self) -> dict[str, object]:
        """Bounded, path-free summary (relative filenames only)."""
        return {
            "manifest_status": "valid" if self.manifest is not None else "invalid",
            "generation": self.generation.to_dict(),
            "embedding": self.embedding.to_dict(),
        }


def current_platform_id(
    *, system: str | None = None, machine: str | None = None
) -> str:
    """Normalized ``<os>-<arch>`` id for this host (test-injectable)."""
    os_name = (system or platform.system()).lower()
    if os_name.startswith("win"):
        os_part = "windows"
    elif os_name.startswith("linux"):
        os_part = "linux"
    elif os_name.startswith("darwin"):
        os_part = "macos"
    else:
        os_part = os_name or "unknown"
    arch_raw = (machine or platform.machine()).lower()
    if arch_raw in {"amd64", "x86_64", "x64"}:
        arch_part = "x86_64"
    elif arch_raw in {"arm64", "aarch64"}:
        arch_part = "arm64"
    else:
        arch_part = arch_raw or "unknown"
    return f"{os_part}-{arch_part}"


# -- parsing helpers ------------------------------------------------------------


def _bounded(reason: str, limit: int = 160) -> str:
    cleaned = " ".join(reason.split())
    return cleaned[:limit]


def _keys(obj: object, expected: set[str], ctx: str, reasons: list[str]) -> dict:
    if not isinstance(obj, dict):
        reasons.append(f"{ctx}: must be an object")
        return {}
    keys = set(obj.keys())
    for missing in sorted(expected - keys):
        reasons.append(f"{ctx}: missing field {missing!r}")
    for extra in sorted(keys - expected):
        reasons.append(f"{ctx}: unknown field {extra!r}")
    return obj


def _str(obj: dict, field: str, ctx: str, reasons: list[str]) -> str:
    value = obj.get(field)
    if not isinstance(value, str) or not value.strip():
        reasons.append(f"{ctx}.{field}: must be a non-empty string")
        return ""
    return value.strip()


def _pos_int(obj: dict, field: str, ctx: str, reasons: list[str]) -> int:
    value = obj.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        reasons.append(f"{ctx}.{field}: must be a positive integer")
        return 0
    return value


def _sha(obj: dict, field: str, ctx: str, reasons: list[str]) -> str:
    value = obj.get(field)
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        reasons.append(f"{ctx}.{field}: must be a lowercase SHA-256 digest")
        return ""
    return value


def _revision(value: str, ctx: str, reasons: list[str]) -> str:
    if value.lower() in _MUTABLE_REVISIONS:
        reasons.append(f"{ctx}: mutable revision {value!r} is not allowed")
    elif not (_COMMIT_RE.match(value) or _VERSION_TAG_RE.match(value)):
        reasons.append(f"{ctx}: revision must be an immutable commit or version tag")
    return value


def _relative_path(value: str, ctx: str, reasons: list[str]) -> str:
    if (
        not value
        or value.startswith(("/", "\\"))
        or _DRIVE_RE.match(value)
        or "\\" in value
        or "\x00" in value
    ):
        reasons.append(f"{ctx}: path must be relative using '/' separators")
        return value
    parts = [part for part in value.split("/") if part not in ("", ".")]
    if not parts or ".." in parts:
        reasons.append(f"{ctx}: path must not contain traversal")
    return value


def _parse_license(obj: object, ctx: str, reasons: list[str]) -> LicenseInfo:
    data = _keys(obj, {"name", "redistribution"}, ctx, reasons)
    name = _str(data, "name", ctx, reasons)
    redistribution = data.get("redistribution")
    if not isinstance(redistribution, bool):
        reasons.append(f"{ctx}.redistribution: must be a boolean")
        redistribution = False
    return LicenseInfo(name=name, redistribution=redistribution)


def _parse(data: object) -> tuple[BundleManifest | None, dict[str, list[str]]]:
    """Parse strictly; reasons keyed by section (manifest/generation/embedding)."""
    reasons: dict[str, list[str]] = {"manifest": [], "generation": [], "embedding": []}
    root = _keys(
        data,
        {
            "schema_version",
            "bundle_format_version",
            "app_compatibility_version",
            "supported_platforms",
            "generation_model",
            "generation_runtime",
            "embedding",
            "default_profile",
        },
        "manifest",
        reasons["manifest"],
    )
    schema_version = root.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        reasons["manifest"].append(
            f"manifest.schema_version: unsupported {schema_version!r} (expected {SCHEMA_VERSION})"
        )
    bundle_format_version = _pos_int(
        root, "bundle_format_version", "manifest", reasons["manifest"]
    )
    app_compat = _str(
        root, "app_compatibility_version", "manifest", reasons["manifest"]
    )
    platforms_raw = root.get("supported_platforms")
    platforms: tuple[str, ...] = ()
    if (
        not isinstance(platforms_raw, list)
        or not platforms_raw
        or not all(isinstance(item, str) and item.strip() for item in platforms_raw)
    ):
        reasons["manifest"].append(
            "manifest.supported_platforms: must be a non-empty list of platform ids"
        )
    else:
        platforms = tuple(str(item).strip() for item in platforms_raw)

    # Generation model.
    gen = reasons["generation"]
    gm = _keys(
        root.get("generation_model"),
        {
            "model_id",
            "publisher",
            "upstream_source",
            "revision",
            "architecture",
            "parameter_count",
            "quantization",
            "filename",
            "size_bytes",
            "sha256",
            "license",
        },
        "generation_model",
        gen,
    )
    model = GenerationModelSpec(
        model_id=_str(gm, "model_id", "generation_model", gen),
        publisher=_str(gm, "publisher", "generation_model", gen),
        upstream_source=_str(gm, "upstream_source", "generation_model", gen),
        revision=_revision(
            _str(gm, "revision", "generation_model", gen),
            "generation_model.revision",
            gen,
        ),
        architecture=_str(gm, "architecture", "generation_model", gen),
        parameter_count=_pos_int(gm, "parameter_count", "generation_model", gen),
        quantization=_str(gm, "quantization", "generation_model", gen),
        filename=_relative_path(
            _str(gm, "filename", "generation_model", gen),
            "generation_model.filename",
            gen,
        ),
        size_bytes=_pos_int(gm, "size_bytes", "generation_model", gen),
        sha256=_sha(gm, "sha256", "generation_model", gen),
        license=_parse_license(gm.get("license"), "generation_model.license", gen),
    )
    if model.quantization and not re.match(r"^[A-Za-z]\d", model.quantization):
        gen.append(
            "generation_model.quantization: must be a quantization class such as Q4_K_M"
        )

    # Generation runtime.
    gr = _keys(
        root.get("generation_runtime"),
        {
            "name",
            "executable_filename",
            "version",
            "api_compatibility",
            "size_bytes",
            "sha256",
            "platform",
            "architecture",
            "native_libraries",
            "license",
        },
        "generation_runtime",
        gen,
    )
    libraries: list[NativeLibrarySpec] = []
    libs_raw = gr.get("native_libraries")
    if libs_raw is None:
        libs_raw = []
    if not isinstance(libs_raw, list):
        gen.append("generation_runtime.native_libraries: must be a list")
        libs_raw = []
    for index, entry in enumerate(libs_raw):
        lib_ctx = f"generation_runtime.native_libraries[{index}]"
        lib = _keys(entry, {"filename", "size_bytes", "sha256"}, lib_ctx, gen)
        libraries.append(
            NativeLibrarySpec(
                filename=_relative_path(
                    _str(lib, "filename", lib_ctx, gen), f"{lib_ctx}.filename", gen
                ),
                size_bytes=_pos_int(lib, "size_bytes", lib_ctx, gen),
                sha256=_sha(lib, "sha256", lib_ctx, gen),
            )
        )
    runtime_name = _str(gr, "name", "generation_runtime", gen)
    if runtime_name and runtime_name != "llama.cpp":
        gen.append(
            f"generation_runtime.name: unsupported runtime {runtime_name!r} (expected 'llama.cpp')"
        )
    runtime = GenerationRuntimeSpec(
        name=runtime_name or "llama.cpp",
        executable_filename=_relative_path(
            _str(gr, "executable_filename", "generation_runtime", gen),
            "generation_runtime.executable_filename",
            gen,
        ),
        version=_revision(
            _str(gr, "version", "generation_runtime", gen),
            "generation_runtime.version",
            gen,
        ),
        api_compatibility=_str(gr, "api_compatibility", "generation_runtime", gen),
        size_bytes=_pos_int(gr, "size_bytes", "generation_runtime", gen),
        sha256=_sha(gr, "sha256", "generation_runtime", gen),
        platform=_str(gr, "platform", "generation_runtime", gen),
        architecture=_str(gr, "architecture", "generation_runtime", gen),
        native_libraries=tuple(libraries),
        license=_parse_license(gr.get("license"), "generation_runtime.license", gen),
    )

    # Embedding.
    emb = reasons["embedding"]
    em = _keys(
        root.get("embedding"),
        {
            "provider_identity",
            "runtime_version",
            "model_id",
            "revision",
            "model_relative_dir",
            "artifacts",
            "dimension",
            "pooling",
            "preprocessing",
            "truncation_policy",
            "max_input_tokens",
            "normalization",
            "preprocessing_version",
            "max_batch_size",
            "license",
        },
        "embedding",
        emb,
    )
    artifacts: list[ArtifactSpec] = []
    arts_raw = em.get("artifacts")
    if not isinstance(arts_raw, list) or not arts_raw:
        emb.append("embedding.artifacts: must be a non-empty list")
        arts_raw = []
    for index, entry in enumerate(arts_raw):
        art_ctx = f"embedding.artifacts[{index}]"
        art = _keys(entry, {"filename", "size_bytes", "sha256"}, art_ctx, emb)
        artifacts.append(
            ArtifactSpec(
                filename=_relative_path(
                    _str(art, "filename", art_ctx, emb), f"{art_ctx}.filename", emb
                ),
                size_bytes=_pos_int(art, "size_bytes", art_ctx, emb),
                sha256=_sha(art, "sha256", art_ctx, emb),
            )
        )
    normalization = _str(em, "normalization", "embedding", emb)
    if normalization and normalization not in {"l2", "none"}:
        emb.append("embedding.normalization: must be 'l2' or 'none'")
    dimension = _pos_int(em, "dimension", "embedding", emb)
    max_batch = _pos_int(em, "max_batch_size", "embedding", emb)
    if max_batch > 1024:
        emb.append("embedding.max_batch_size: must be <= 1024")
    embedding = EmbeddingSpec(
        provider_identity=_str(em, "provider_identity", "embedding", emb),
        runtime_version=_revision(
            _str(em, "runtime_version", "embedding", emb),
            "embedding.runtime_version",
            emb,
        ),
        model_id=_str(em, "model_id", "embedding", emb),
        revision=_revision(
            _str(em, "revision", "embedding", emb), "embedding.revision", emb
        ),
        model_relative_dir=_relative_path(
            _str(em, "model_relative_dir", "embedding", emb),
            "embedding.model_relative_dir",
            emb,
        ),
        artifacts=tuple(artifacts),
        dimension=dimension,
        pooling=_str(em, "pooling", "embedding", emb),
        preprocessing=_str(em, "preprocessing", "embedding", emb),
        truncation_policy=_str(em, "truncation_policy", "embedding", emb),
        max_input_tokens=_pos_int(em, "max_input_tokens", "embedding", emb),
        normalization=normalization,
        preprocessing_version=_str(em, "preprocessing_version", "embedding", emb),
        max_batch_size=max_batch,
        license=_parse_license(em.get("license"), "embedding.license", emb),
    )

    # Default profile (compatibility metadata; CPU-safe §2 values).
    prof = reasons["manifest"]
    pr = _keys(
        root.get("default_profile"),
        {
            "context_tokens",
            "max_output_tokens",
            "temperature",
            "generation_slots",
            "batch_size",
            "micro_batch_size",
            "mmap_enabled",
            "mlock_enabled",
            "requested_gpu_layers",
            "idle_unload_seconds",
        },
        "default_profile",
        prof,
    )
    temperature = pr.get("temperature")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not 0.0 <= float(temperature) <= 2.0
    ):
        prof.append("default_profile.temperature: must be a number in [0, 2]")
        temperature = 0.1
    idle_raw = pr.get("idle_unload_seconds")
    if (
        isinstance(idle_raw, bool)
        or not isinstance(idle_raw, (int, float))
        or float(idle_raw) < 0
    ):
        prof.append("default_profile.idle_unload_seconds: must be a number >= 0")
        idle_raw = 120.0
    gpu_layers_raw = pr.get("requested_gpu_layers")
    gpu_layers = (
        gpu_layers_raw
        if isinstance(gpu_layers_raw, int) and not isinstance(gpu_layers_raw, bool)
        else -1
    )
    profile = DefaultProfileSpec(
        context_tokens=_pos_int(pr, "context_tokens", "default_profile", prof),
        max_output_tokens=_pos_int(pr, "max_output_tokens", "default_profile", prof),
        temperature=float(temperature),
        generation_slots=_pos_int(pr, "generation_slots", "default_profile", prof),
        batch_size=_pos_int(pr, "batch_size", "default_profile", prof),
        micro_batch_size=_pos_int(pr, "micro_batch_size", "default_profile", prof),
        mmap_enabled=pr.get("mmap_enabled") is True,
        mlock_enabled=pr.get("mlock_enabled") is True,
        requested_gpu_layers=gpu_layers,
        idle_unload_seconds=float(idle_raw),
    )
    if pr.get("mmap_enabled") is not True:
        prof.append("default_profile.mmap_enabled: CPU-safe default requires true")
    if profile.mlock_enabled:
        prof.append("default_profile.mlock_enabled: CPU-safe default requires false")
    if profile.requested_gpu_layers != 0:
        prof.append("default_profile.requested_gpu_layers: CPU-safe default requires 0")

    manifest = BundleManifest(
        schema_version=schema_version if isinstance(schema_version, int) else -1,
        bundle_format_version=bundle_format_version,
        app_compatibility_version=app_compat,
        supported_platforms=platforms,
        generation_model=model,
        generation_runtime=runtime,
        embedding=embedding,
        default_profile=profile,
    )
    if any(reasons.values()):
        return None, reasons
    return manifest, reasons


# -- file validation --------------------------------------------------------------


def _resolve_within(
    root: Path, filename: str, label: str, reasons: list[str]
) -> Path | None:
    root_resolved = root.resolve()
    candidate = root_resolved / filename
    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError):
        reasons.append(f"{label}: cannot resolve path for {filename!r}")
        return None
    if not resolved.is_relative_to(root_resolved):
        reasons.append(f"{label}: path {filename!r} escapes the bundle root")
        return None
    return resolved


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_file(
    root: Path,
    filename: str,
    size_bytes: int,
    sha256: str,
    label: str,
    reasons: list[str],
    *,
    verify_hash: bool,
    expect_gguf: bool = False,
) -> None:
    path = _resolve_within(root, filename, label, reasons)
    if path is None:
        return
    if not path.is_file():
        reasons.append(f"{label}: missing file {filename!r}")
        return
    try:
        actual_size = path.stat().st_size
    except OSError:
        reasons.append(f"{label}: cannot stat {filename!r}")
        return
    if actual_size != size_bytes:
        reasons.append(
            f"{label}: size mismatch for {filename!r} (declared {size_bytes}, actual {actual_size})"
        )
        return
    if expect_gguf:
        try:
            with path.open("rb") as handle:
                magic = handle.read(4)
        except OSError:
            reasons.append(f"{label}: cannot read {filename!r}")
            return
        if magic != b"GGUF":
            reasons.append(f"{label}: {filename!r} is not a GGUF file")
            return
    if verify_hash:
        try:
            actual = _sha256_file(path)
        except OSError:
            reasons.append(f"{label}: cannot read {filename!r}")
            return
        if actual != sha256:
            reasons.append(f"{label}: SHA-256 mismatch for {filename!r}")


def load_manifest(bundle_root: Path) -> BundleManifest:
    """Load and strictly parse the manifest or raise with bounded reasons."""
    manifest_path = Path(bundle_root) / MANIFEST_FILENAME
    try:
        raw = manifest_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BundleManifestError(
            (f"manifest: cannot read {MANIFEST_FILENAME} ({type(exc).__name__})",)
        ) from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BundleManifestError((f"manifest: invalid JSON ({exc.msg})",)) from exc
    manifest, reasons = _parse(data)
    flat = tuple(_bounded(r) for values in reasons.values() for r in values)
    if manifest is None or flat:
        raise BundleManifestError(flat or ("manifest: invalid",))
    return manifest


def bundle_generation_identity(bundle_root: Path) -> str | None:
    """Configured generation model identity from the manifest, if any.

    Parse-only (no hashing/model load); ``None`` when absent/invalid.
    """
    try:
        manifest = load_manifest(Path(bundle_root))
    except BundleManifestError:
        return None
    return manifest.generation_model.model_id


def validate_bundle(
    bundle_root: Path,
    *,
    host_platform: str | None = None,
    verify_hashes: bool = True,
) -> BundleValidation:
    """Validate generation and embedding sections independently.

    Pure with respect to artifacts: reads files, never writes,
    renames, deletes, or contacts the network.
    """
    root = Path(bundle_root)
    host = host_platform or current_platform_id()
    try:
        manifest = load_manifest(root)
    except BundleManifestError as exc:
        blocked_gen = SectionResult(False, MODEL_BLOCKED, exc.reasons)
        blocked_emb = SectionResult(False, EMBEDDING_BLOCKED, exc.reasons)
        return BundleValidation(None, blocked_gen, blocked_emb, exc.reasons)

    gen_reasons: list[str] = []
    emb_reasons: list[str] = []
    if host not in manifest.supported_platforms:
        gen_reasons.append(
            f"manifest.supported_platforms: host platform {host!r} is unsupported"
        )
        emb_reasons.append(
            f"manifest.supported_platforms: host platform {host!r} is unsupported"
        )
    runtime = manifest.generation_runtime
    if runtime.platform != host:
        gen_reasons.append(
            f"generation_runtime.platform: bundle runtime targets {runtime.platform!r}, host is {host!r}"
        )
    host_arch = host.rsplit("-", 1)[-1]
    if runtime.architecture != host_arch:
        gen_reasons.append(
            f"generation_runtime.architecture: bundle runtime targets {runtime.architecture!r}, host is {host_arch!r}"
        )

    model = manifest.generation_model
    _check_file(
        root,
        model.filename,
        model.size_bytes,
        model.sha256,
        "generation_model",
        gen_reasons,
        verify_hash=verify_hashes,
        expect_gguf=True,
    )
    _check_file(
        root,
        runtime.executable_filename,
        runtime.size_bytes,
        runtime.sha256,
        "generation_runtime",
        gen_reasons,
        verify_hash=verify_hashes,
    )
    for library in runtime.native_libraries:
        _check_file(
            root,
            library.filename,
            library.size_bytes,
            library.sha256,
            "generation_runtime.native_library",
            gen_reasons,
            verify_hash=verify_hashes,
        )

    for artifact in manifest.embedding.artifacts:
        _check_file(
            root,
            artifact.filename,
            artifact.size_bytes,
            artifact.sha256,
            "embedding.artifact",
            emb_reasons,
            verify_hash=verify_hashes,
        )
    # Declared model directory must exist inside the root.
    if (
        _resolve_within(
            root,
            manifest.embedding.model_relative_dir,
            "embedding.model_relative_dir",
            emb_reasons,
        )
        is None
    ):
        pass
    elif not (root / manifest.embedding.model_relative_dir).is_dir():
        emb_reasons.append("embedding.model_relative_dir: directory does not exist")

    gen_reasons = [_bounded(r) for r in gen_reasons]
    emb_reasons = [_bounded(r) for r in emb_reasons]
    return BundleValidation(
        manifest,
        SectionResult(
            not gen_reasons,
            None if not gen_reasons else MODEL_BLOCKED,
            tuple(gen_reasons),
        ),
        SectionResult(
            not emb_reasons,
            None if not emb_reasons else EMBEDDING_BLOCKED,
            tuple(emb_reasons),
        ),
    )

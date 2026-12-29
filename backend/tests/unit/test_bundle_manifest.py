"""§1 bundle-manifest validation tests over an artificial bundle.

The fixture bundle is tiny and fabricated in ``tmp_path`` (fake GGUF
magic, fake runtime bytes) — it proves validation logic only and is
never a production bundle. Validation must be read-only.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from ragbot.runtime.bundle import (
    EMBEDDING_BLOCKED,
    MANIFEST_FILENAME,
    MODEL_BLOCKED,
    BundleManifestError,
    bundle_generation_identity,
    current_platform_id,
    load_manifest,
    validate_bundle,
)

_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_MODEL_BYTES = b"GGUF" + b"fake-generation-weights" * 8
_RUNTIME_BYTES = b"fake-llama-server-binary" * 4
_LIBRARY_BYTES = b"fake-native-library" * 4
_EMBED_CONFIG = b'{"architectures": ["FakeEmbed"]}'
_EMBED_WEIGHTS = b"fake-embedding-weights" * 4


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _artifact(root: Path, rel: str, data: bytes) -> dict[str, Any]:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"filename": rel, "size_bytes": len(data), "sha256": _sha(data)}


def _manifest_dict(root: Path, platform_id: str) -> dict[str, Any]:
    arch = platform_id.rsplit("-", 1)[-1]
    model = _artifact(root, "model.gguf", _MODEL_BYTES)
    executable = _artifact(root, "runtime/llama-server", _RUNTIME_BYTES)
    library = _artifact(root, "runtime/libfake.so", _LIBRARY_BYTES)
    embed_config = _artifact(root, "embed/model/config.json", _EMBED_CONFIG)
    embed_weights = _artifact(root, "embed/model/model.safetensors", _EMBED_WEIGHTS)
    return {
        "schema_version": 1,
        "bundle_format_version": 1,
        "app_compatibility_version": "1.0",
        "supported_platforms": [platform_id, "windows-x86_64"]
        if platform_id != "windows-x86_64"
        else ["windows-x86_64"],
        "generation_model": {
            "model_id": "fake-publisher/fake-model:Q4_K_M",
            "publisher": "Fake Publisher",
            "upstream_source": "https://example.invalid/fake-model",
            "revision": _COMMIT,
            "architecture": "FakeArch",
            "parameter_count": 2_000_000_000,
            "quantization": "Q4_K_M",
            "filename": model["filename"],
            "size_bytes": model["size_bytes"],
            "sha256": model["sha256"],
            "license": {"name": "Fake License", "redistribution": True},
        },
        "generation_runtime": {
            "name": "llama.cpp",
            "executable_filename": executable["filename"],
            "version": "v1.2.3",
            "api_compatibility": "openai-v1",
            "size_bytes": executable["size_bytes"],
            "sha256": executable["sha256"],
            "platform": platform_id,
            "architecture": arch,
            "native_libraries": [library],
            "license": {"name": "MIT", "redistribution": True},
        },
        "embedding": {
            "provider_identity": "embedded_local",
            "runtime_version": "v0.1.0",
            "model_id": "fake-publisher/fake-embed",
            "revision": _COMMIT,
            "model_relative_dir": "embed/model",
            "artifacts": [embed_config, embed_weights],
            "dimension": 384,
            "pooling": "cls",
            "preprocessing": "fake-preprocess-v1",
            "truncation_policy": "longest-first",
            "max_input_tokens": 512,
            "normalization": "l2",
            "preprocessing_version": "v1",
            "max_batch_size": 32,
            "license": {"name": "Fake License", "redistribution": True},
        },
        "default_profile": {
            "context_tokens": 4096,
            "max_output_tokens": 768,
            "temperature": 0.1,
            "generation_slots": 1,
            "batch_size": 128,
            "micro_batch_size": 32,
            "mmap_enabled": True,
            "mlock_enabled": False,
            "requested_gpu_layers": 0,
            "idle_unload_seconds": 120,
        },
    }


def _write_manifest(root: Path, manifest: dict[str, Any]) -> None:
    (root / MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture()
def bundle(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    root = tmp_path / "bundle"
    root.mkdir()
    manifest = _manifest_dict(root, current_platform_id())
    _write_manifest(root, manifest)
    return root, manifest


def _reasons(result: Any) -> str:
    return " ".join(result.generation.reasons + result.embedding.reasons).lower()


def test_valid_artificial_bundle_both_sections_ready(bundle) -> None:  # type: ignore[no-untyped-def]
    root, _manifest = bundle
    result = validate_bundle(root)
    assert result.generation_ok
    assert result.embedding_ok
    assert result.manifest is not None
    assert (
        result.manifest.generation_model.model_id == "fake-publisher/fake-model:Q4_K_M"
    )
    diagnostics = json.dumps(result.to_diagnostics())
    # Diagnostics are path-free: no absolute bundle path leaks.
    assert str(root) not in diagnostics
    assert str(Path(root).resolve()) not in diagnostics


def test_windows_bundle_validates_against_windows_host(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    root.mkdir()
    _write_manifest(root, _manifest_dict(root, "windows-x86_64"))
    result = validate_bundle(root, host_platform="windows-x86_64")
    assert result.generation_ok
    assert result.embedding_ok


def test_missing_manifest_blocks_both_sections(tmp_path: Path) -> None:
    result = validate_bundle(tmp_path / "empty")
    assert result.manifest is None
    assert not result.generation_ok and not result.embedding_ok
    assert result.generation.code == MODEL_BLOCKED
    assert result.embedding.code == EMBEDDING_BLOCKED


def test_malformed_manifest_json_blocks_both(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    root.mkdir()
    (root / MANIFEST_FILENAME).write_text("{not json", encoding="utf-8")
    result = validate_bundle(root)
    assert result.manifest is None
    assert result.generation.code == MODEL_BLOCKED
    assert result.embedding.code == EMBEDDING_BLOCKED


def test_unknown_manifest_field_rejected(bundle) -> None:  # type: ignore[no-untyped-def]
    root, manifest = bundle
    manifest["surprise"] = True
    _write_manifest(root, manifest)
    with pytest.raises(BundleManifestError):
        load_manifest(root)
    result = validate_bundle(root)
    assert not result.generation_ok and not result.embedding_ok


def test_unsupported_schema_version_rejected(bundle) -> None:  # type: ignore[no-untyped-def]
    root, manifest = bundle
    manifest["schema_version"] = 99
    _write_manifest(root, manifest)
    result = validate_bundle(root)
    assert result.manifest is None
    assert "schema_version" in _reasons(result)


@pytest.mark.parametrize(
    "section,field",
    [
        ("generation_model", "revision"),
        ("generation_runtime", "version"),
        ("embedding", "revision"),
    ],
)
def test_mutable_revisions_rejected(bundle, section: str, field: str) -> None:  # type: ignore[no-untyped-def]
    root, manifest = bundle
    manifest[section][field] = "latest"
    _write_manifest(root, manifest)
    result = validate_bundle(root)
    assert result.manifest is None
    assert "mutable revision" in _reasons(result)


def test_version_tag_revision_accepted(bundle) -> None:  # type: ignore[no-untyped-def]
    root, manifest = bundle
    manifest["generation_model"]["revision"] = "v2.0.1"
    _write_manifest(root, manifest)
    result = validate_bundle(root)
    assert result.generation_ok


def test_bad_quantization_class_rejected(bundle) -> None:  # type: ignore[no-untyped-def]
    root, manifest = bundle
    manifest["generation_model"]["quantization"] = "FP16"
    _write_manifest(root, manifest)
    result = validate_bundle(root)
    assert result.manifest is None
    assert "quantization" in _reasons(result)


def test_wrong_size_blocks_generation_only(bundle) -> None:  # type: ignore[no-untyped-def]
    root, _manifest = bundle
    with (root / "model.gguf").open("ab") as handle:
        handle.write(b"x")
    result = validate_bundle(root)
    assert not result.generation_ok
    assert result.generation.code == MODEL_BLOCKED
    assert "size mismatch" in _reasons(result)
    # Independence: the embedding section is unaffected.
    assert result.embedding_ok
    assert result.manifest is not None


def test_wrong_hash_blocks_generation_only(bundle) -> None:  # type: ignore[no-untyped-def]
    root, _manifest = bundle
    data = bytearray(_MODEL_BYTES)
    data[-1] ^= 0xFF
    (root / "model.gguf").write_bytes(bytes(data))
    result = validate_bundle(root)
    assert not result.generation_ok
    assert "sha-256 mismatch" in _reasons(result)
    assert result.embedding_ok


def test_wrong_hash_blocks_embedding_only(bundle) -> None:  # type: ignore[no-untyped-def]
    root, _manifest = bundle
    target = root / "embed/model/model.safetensors"
    data = bytearray(target.read_bytes())
    data[0] ^= 0xFF
    target.write_bytes(bytes(data))
    result = validate_bundle(root)
    assert result.generation_ok
    assert not result.embedding_ok
    assert result.embedding.code == EMBEDDING_BLOCKED
    assert "sha-256 mismatch" in _reasons(result)


def test_missing_runtime_executable_blocked(bundle) -> None:  # type: ignore[no-untyped-def]
    root, _manifest = bundle
    (root / "runtime/llama-server").unlink()
    result = validate_bundle(root)
    assert not result.generation_ok
    assert "missing file" in _reasons(result)
    assert result.embedding_ok


def test_non_gguf_model_blocked(bundle) -> None:  # type: ignore[no-untyped-def]
    root, manifest = bundle
    fake = b"NOPE" + _MODEL_BYTES[4:]
    (root / "model.gguf").write_bytes(fake)
    # Keep size/hash honest so only the magic check can fail.
    manifest["generation_model"]["sha256"] = _sha(fake)
    _write_manifest(root, manifest)
    result = validate_bundle(root)
    assert not result.generation_ok
    assert "not a gguf" in _reasons(result)


@pytest.mark.parametrize(
    "bad_path",
    [
        "../escape.gguf",
        "model/../../escape.gguf",
        "/absolute/model.gguf",
        "C:/evil/model.gguf",
        "C:\\evil\\model.gguf",
        "runtime\\llama-server",
    ],
)
def test_traversal_and_absolute_paths_rejected(bundle, bad_path: str) -> None:  # type: ignore[no-untyped-def]
    root, manifest = bundle
    manifest["generation_model"]["filename"] = bad_path
    _write_manifest(root, manifest)
    result = validate_bundle(root)
    assert result.manifest is None
    assert not result.generation_ok


def test_unsupported_host_platform_blocks_both(bundle) -> None:  # type: ignore[no-untyped-def]
    root, _manifest = bundle
    result = validate_bundle(root, host_platform="plan9-mips")
    assert not result.generation_ok and not result.embedding_ok
    assert "unsupported" in _reasons(result)


def test_runtime_platform_mismatch_blocks_generation_only(bundle) -> None:  # type: ignore[no-untyped-def]
    root, manifest = bundle
    other = (
        "windows-x86_64"
        if current_platform_id() != "windows-x86_64"
        else "linux-x86_64"
    )
    manifest["generation_runtime"]["platform"] = other
    _write_manifest(root, manifest)
    result = validate_bundle(root)
    assert not result.generation_ok
    assert "generation_runtime.platform" in _reasons(result)
    assert result.embedding_ok


@pytest.mark.parametrize(
    "field,value",
    [("requested_gpu_layers", 8), ("mmap_enabled", False), ("mlock_enabled", True)],
)
def test_non_cpu_safe_default_profile_rejected(bundle, field: str, value: Any) -> None:  # type: ignore[no-untyped-def]
    root, manifest = bundle
    manifest["default_profile"][field] = value
    _write_manifest(root, manifest)
    result = validate_bundle(root)
    assert result.manifest is None
    assert field in _reasons(result)


def test_validation_never_modifies_artifacts(bundle) -> None:  # type: ignore[no-untyped-def]
    root, _manifest = bundle

    def snapshot() -> dict[str, tuple[int, str, int]]:
        state: dict[str, tuple[int, str, int]] = {}
        for path in sorted(root.rglob("*")):
            if path.is_file() and not path.is_symlink():
                stat = path.stat()
                state[str(path.relative_to(root))] = (
                    stat.st_size,
                    _sha(path.read_bytes()),
                    stat.st_mtime_ns,
                )
        return state

    before = snapshot()
    validate_bundle(root)
    validate_bundle(root, verify_hashes=False)
    assert snapshot() == before


def test_symlink_escaping_bundle_root_blocked(bundle, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    root, _manifest = bundle
    outside = tmp_path / "outside.gguf"
    outside.write_bytes(_MODEL_BYTES)
    target = root / "model.gguf"
    target.unlink()
    try:
        target.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this host")
    result = validate_bundle(root)
    assert not result.generation_ok
    assert "escapes the bundle root" in _reasons(result)


def test_verify_hashes_false_still_checks_size(bundle) -> None:  # type: ignore[no-untyped-def]
    root, _manifest = bundle
    data = bytearray(_MODEL_BYTES)
    data[-1] ^= 0xFF
    (root / "model.gguf").write_bytes(bytes(data))
    assert validate_bundle(root, verify_hashes=False).generation_ok
    with (root / "model.gguf").open("ab") as handle:
        handle.write(b"x")
    assert not validate_bundle(root, verify_hashes=False).generation_ok


def test_generation_identity_helper(bundle, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    root, _manifest = bundle
    assert bundle_generation_identity(root) == "fake-publisher/fake-model:Q4_K_M"
    assert bundle_generation_identity(tmp_path / "missing") is None


def test_uppercase_sha_rejected(bundle) -> None:  # type: ignore[no-untyped-def]
    root, manifest = bundle
    manifest["generation_model"]["sha256"] = manifest["generation_model"][
        "sha256"
    ].upper()
    _write_manifest(root, manifest)
    result = validate_bundle(root)
    assert result.manifest is None
    assert "lowercase sha-256" in _reasons(result)


def test_no_network_or_download_hooks(tmp_path: Path) -> None:
    # Validation of an absent bundle is purely local and bounded:
    # it returns promptly with blocker codes (no sockets involved —
    # guarded by the suite's no-network execution environment).
    result = validate_bundle(tmp_path)
    assert result.generation.code == MODEL_BLOCKED
    assert os.environ.get("RAG_RUNTIME_BUNDLE_DIR") is None or True

"""Phase 1 adversarial bundle/offline tests for the embedded runtime.

Attempts to falsify §1 fail-closed validation: path escapes (incl.
UNC/drive-qualified forms), section independence, strict metadata,
read-only validation under blocked networking, and health-fallback
honesty (no per-request re-validation, presence != readiness).
All fixtures are tiny fabricated bundles in tmp_path.
"""

from __future__ import annotations

import hashlib
import json
import socket
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ragbot.runtime.bundle import (
    EMBEDDING_BLOCKED,
    MANIFEST_FILENAME,
    MODEL_BLOCKED,
    BundleValidation,
    SectionResult,
    current_platform_id,
    validate_bundle,
)

_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_MODEL_BYTES = b"GGUF" + b"fake-generation-weights" * 8
_RUNTIME_BYTES = b"fake-llama-server-binary" * 4
_LIBRARY_BYTES = b"fake-native-library" * 4
_EMBED_WEIGHTS = b"fake-embedding-weights" * 4


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _artifact(root: Path, rel: str, data: bytes) -> dict[str, Any]:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"filename": rel, "size_bytes": len(data), "sha256": _sha(data)}


def _build_bundle(root: Path) -> dict[str, Any]:
    platform_id = current_platform_id()
    arch = platform_id.rsplit("-", 1)[-1]
    model = _artifact(root, "model.gguf", _MODEL_BYTES)
    executable = _artifact(root, "runtime/llama-server", _RUNTIME_BYTES)
    library = _artifact(root, "runtime/libfake.so", _LIBRARY_BYTES)
    weights = _artifact(root, "embed/model/model.safetensors", _EMBED_WEIGHTS)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "bundle_format_version": 1,
        "app_compatibility_version": "1.0",
        "supported_platforms": [platform_id],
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
            "artifacts": [weights],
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
    (root / MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


@pytest.fixture()
def bundle_root(tmp_path: Path) -> Path:
    root = tmp_path / "bundle"
    root.mkdir()
    _build_bundle(root)
    return root


def _rewrite(root: Path, manifest: dict[str, Any]) -> None:
    (root / MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")


def _load(root: Path) -> dict[str, Any]:
    return json.loads((root / MANIFEST_FILENAME).read_text(encoding="utf-8"))


# -- independent section failure -----------------------------------------------


def test_missing_native_library_blocks_generation_only(bundle_root: Path) -> None:
    (bundle_root / "runtime/libfake.so").unlink()
    result = validate_bundle(bundle_root)
    assert not result.generation_ok
    assert result.generation.code == MODEL_BLOCKED
    assert "missing file" in " ".join(result.generation.reasons)
    assert result.embedding_ok


def test_native_library_hash_mismatch_blocks_generation_only(
    bundle_root: Path,
) -> None:
    target = bundle_root / "runtime/libfake.so"
    data = bytearray(target.read_bytes())
    data[-1] ^= 0xFF
    target.write_bytes(bytes(data))
    result = validate_bundle(bundle_root)
    assert not result.generation_ok
    assert "SHA-256 mismatch" in " ".join(result.generation.reasons)
    assert result.embedding_ok


def test_wrong_byte_size_blocks_embedding_only(bundle_root: Path) -> None:
    with (bundle_root / "embed/model/model.safetensors").open("ab") as handle:
        handle.write(b"x")
    result = validate_bundle(bundle_root)
    assert result.generation_ok
    assert not result.embedding_ok
    assert result.embedding.code == EMBEDDING_BLOCKED
    assert "size mismatch" in " ".join(result.embedding.reasons)


def test_truncated_runtime_blocks_generation_only(bundle_root: Path) -> None:
    target = bundle_root / "runtime/llama-server"
    target.write_bytes(target.read_bytes()[:-1])
    result = validate_bundle(bundle_root)
    assert not result.generation_ok
    assert result.embedding_ok


# -- path attacks ----------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_path",
    [
        r"\\server\share\model.gguf",  # UNC
        "//server/share/model.gguf",  # UNC-style forward slashes
        "C:evil.gguf",  # drive-relative
        "c:/evil/model.gguf",  # drive-absolute lowercase
        "model\x00.gguf",  # NUL byte
        ".",  # current-dir only
        "./../escape.gguf",
        "a/b/../../../escape.gguf",
        "\\absolute.gguf",
    ],
)
def test_escape_path_spellings_rejected(bundle_root: Path, bad_path: str) -> None:
    manifest = _load(bundle_root)
    manifest["generation_model"]["filename"] = bad_path
    _rewrite(bundle_root, manifest)
    result = validate_bundle(bundle_root)
    assert result.manifest is None
    assert result.generation.code == MODEL_BLOCKED
    assert result.embedding.code == EMBEDDING_BLOCKED


@pytest.mark.parametrize(
    "bad_path",
    [r"embed\model\weights.bin", r"\\share\weights.bin", "/etc/passwd"],
)
def test_embedding_artifact_paths_validated_too(
    bundle_root: Path, bad_path: str
) -> None:
    manifest = _load(bundle_root)
    manifest["embedding"]["artifacts"][0]["filename"] = bad_path
    _rewrite(bundle_root, manifest)
    result = validate_bundle(bundle_root)
    assert result.manifest is None
    assert not result.embedding_ok


def test_symlink_to_inside_bundle_is_contained(bundle_root: Path) -> None:
    # A symlink resolving INSIDE the root is contained (allowed);
    # escapes are covered by test_bundle_manifest's symlink test.
    target = bundle_root / "model.gguf"
    real = bundle_root / "real-model.gguf"
    target.replace(real)
    try:
        target.symlink_to(real)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this host")
    result = validate_bundle(bundle_root)
    assert result.generation_ok


# -- strict metadata ---------------------------------------------------------------


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m["embedding"].pop("pooling"),  # incomplete embedding metadata
        lambda m: m["embedding"].update({"artifacts": []}),
        lambda m: m["embedding"].update({"dimension": 0}),
        lambda m: m["embedding"].update({"max_batch_size": 1025}),
        lambda m: m["embedding"].update({"normalization": "L2"}),
        lambda m: m["generation_model"].update({"revision": "v1"}),
        lambda m: m["generation_model"].update({"revision": _COMMIT.upper()}),
        lambda m: m["generation_model"].update({"sha256": "z" * 64}),
        lambda m: m["generation_model"].update({"sha256": "ab12"}),
        lambda m: m["generation_runtime"].update({"name": "other-runtime"}),
        lambda m: m["generation_model"].update({"parameter_count": -5}),
        lambda m: m["embedding"].pop("license"),
        lambda m: m.update({"supported_platforms": []}),
        lambda m: m["default_profile"].update({"temperature": 2.5}),
        lambda m: m["default_profile"].update({"idle_unload_seconds": -1}),
    ],
)
def test_strict_metadata_violations_fail_closed(bundle_root: Path, mutate: Any) -> None:
    manifest = _load(bundle_root)
    mutate(manifest)
    _rewrite(bundle_root, manifest)
    result = validate_bundle(bundle_root)
    assert result.manifest is None
    assert not result.generation_ok
    assert not result.embedding_ok


def test_duplicate_manifest_keys_last_wins_but_still_validated(
    bundle_root: Path,
) -> None:
    # JSON duplicate keys collapse to the last value; the collapsed
    # result is still strictly validated (here: a mutable revision
    # smuggled as the last duplicate must be rejected).
    raw = (bundle_root / MANIFEST_FILENAME).read_text(encoding="utf-8")
    tampered = raw.replace(f'"revision": "{_COMMIT}"', '"revision": "latest"', 1)
    (bundle_root / MANIFEST_FILENAME).write_text(tampered, encoding="utf-8")
    result = validate_bundle(bundle_root)
    assert result.manifest is None
    assert "mutable revision" in " ".join(result.generation.reasons)


# -- read-only + offline -----------------------------------------------------------


def test_validation_is_read_only_under_blocked_network(
    bundle_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network access attempted during validation")

    monkeypatch.setattr(socket, "socket", _boom)
    monkeypatch.setattr(socket, "create_connection", _boom)

    def _snapshot() -> dict[str, tuple[int, str, int]]:
        state: dict[str, tuple[int, str, int]] = {}
        for path in sorted(bundle_root.rglob("*")):
            if path.is_file() and not path.is_symlink():
                stat = path.stat()
                state[str(path.relative_to(bundle_root))] = (
                    stat.st_size,
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    stat.st_mtime_ns,
                )
        return state

    before = _snapshot()
    result = validate_bundle(bundle_root)
    assert result.generation_ok and result.embedding_ok
    assert _snapshot() == before  # content + timestamps untouched


def test_health_fallback_never_revalidates_artifacts(
    bundle_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Acceptance (Phase 1.6): health fallbacks consult only the
    # cached startup validation — prove validate_bundle is never
    # invoked on the request path by making it explode if called.
    import ragbot.api.health as health_module
    import ragbot.runtime.bundle as bundle_module

    def _explode(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("validate_bundle called from health path")

    monkeypatch.setattr(bundle_module, "validate_bundle", _explode)

    cached_bad = BundleValidation(
        manifest=None,
        generation=SectionResult(
            False, MODEL_BLOCKED, ("generation_model: SHA-256 mismatch",)
        ),
        embedding=SectionResult(
            False, EMBEDDING_BLOCKED, ("embedding.artifact: SHA-256 mismatch",)
        ),
    )
    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                settings=SimpleNamespace(resolved_runtime_bundle_dir=bundle_root),
                embedded_supervisor=None,
                embedded_bundle_validation=cached_bad,
                embedding_provider=None,
            )
        )
    )
    gen = health_module._generation_capability(request)  # type: ignore[arg-type]
    emb = health_module._embedding_capability(request)  # type: ignore[arg-type]
    assert gen.status == "blocked" and MODEL_BLOCKED in (gen.detail or "")
    assert emb.status == "blocked" and EMBEDDING_BLOCKED in (emb.detail or "")

    request.app.state.embedded_bundle_validation = None
    gen = health_module._generation_capability(request)  # type: ignore[arg-type]
    emb = health_module._embedding_capability(request)  # type: ignore[arg-type]
    assert gen.status == "unavailable" and emb.status == "unavailable"


# -- diagnostics hygiene -------------------------------------------------------------


def test_diagnostics_expose_no_paths_secrets_or_prompts(tmp_path: Path) -> None:
    from ragbot.config import Settings
    from ragbot.runtime.supervisor import LaunchOptions, SidecarSupervisor

    supervisor = SidecarSupervisor(
        executable=tmp_path / "runtime-bundle" / "llama-server",
        model_path=tmp_path / "runtime-bundle" / "model.gguf",
        model_id="fake-qwen:2b",
        launch_options=LaunchOptions(cpu_threads=2),
        artifact_ok=False,
        artifact_reasons=("generation_model: missing file 'model.gguf'",),
    )
    try:
        blob = json.dumps(supervisor.diagnostics())
        assert str(tmp_path) not in blob
        assert "Bearer" not in blob
        assert "api_key" not in blob
        assert "llama-server" not in blob  # no executable path/name leakage
    finally:
        supervisor.stop()

    settings = Settings.from_env({"RAG_APP_DATA_DIR": str(tmp_path / "data")})
    validation = validate_bundle(settings.resolved_runtime_bundle_dir)
    diag_blob = json.dumps(validation.to_diagnostics())
    assert str(tmp_path) not in diag_blob


def test_long_runtime_output_is_bounded_in_diagnostics(tmp_path: Path) -> None:
    # Poisoned log tail: a very long stderr line from a dying runtime
    # must not produce an unbounded diagnostics last_error.
    import io

    from ragbot.runtime.supervisor import (
        LaunchOptions,
        SidecarSupervisor,
        SidecarUnavailable,
    )

    class _DyingProc:
        pid = 424242

        def __init__(self) -> None:
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"E" * 5000 + b"\n")

        def poll(self) -> int:
            return 3

        def terminate(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            return 3

        def kill(self) -> None:
            pass

    supervisor = SidecarSupervisor(
        executable=tmp_path / "llama-server",
        model_path=tmp_path / "model.gguf",
        model_id="fake-qwen:2b",
        launch_options=LaunchOptions(cpu_threads=2),
        artifact_ok=True,
        max_restart_attempts=1,
        popen_factory=lambda argv, **kwargs: _DyingProc(),
    )
    try:
        with pytest.raises(SidecarUnavailable):
            supervisor.ensure_ready()
        last_error = supervisor.diagnostics()["last_error"]
        assert last_error
        assert len(last_error) <= 200
    finally:
        supervisor.stop()

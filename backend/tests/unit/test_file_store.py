"""Content-addressed file store tests (small fixtures, temp dirs)."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest

from ragbot.storage.files import (
    ContentAddressedFileStore,
    calculate_sha256,
    validate_original_filename,
)


def _part_files(root: Path) -> list[Path]:
    return list(root.rglob("*.part"))


def test_incremental_hashing_matches_hashlib_with_tiny_chunks(tmp_path: Path) -> None:
    source = tmp_path / "data.txt"
    payload = bytes(range(256)) * 40  # >10 KiB, many tiny reads
    source.write_bytes(payload)
    assert calculate_sha256(source, chunk_size=7) == hashlib.sha256(payload).hexdigest()
    with pytest.raises(ValueError, match="chunk_size"):
        calculate_sha256(source, chunk_size=0)


def test_store_layout_and_temp_cleanup(tmp_path: Path) -> None:
    store = ContentAddressedFileStore(tmp_path / "files")
    source = tmp_path / "paper.txt"
    source.write_bytes(b"hello content-addressed world")
    staged = store.stage_path(source, "paper.txt", chunk_size=4)
    assert (
        staged.content_hash
        == hashlib.sha256(b"hello content-addressed world").hexdigest()
    )
    stored = store.finalize(staged, "paper.txt")
    digest = staged.content_hash
    assert stored.created is True
    assert stored.relative_path == f"{digest[:2]}/{digest[2:4]}/{digest}.txt"
    assert stored.path.read_bytes() == b"hello content-addressed world"
    assert _part_files(store.root) == []


def test_duplicate_content_finalizes_to_same_path_once(tmp_path: Path) -> None:
    store = ContentAddressedFileStore(tmp_path / "files")
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_bytes(b"same bytes")
    second.write_bytes(b"same bytes")
    one = store.import_path(first, "a.txt")
    two = store.import_path(second, "b.txt")
    assert one.created is True
    assert two.created is False
    assert one.path == two.path
    assert _part_files(store.root) == []


def test_stage_stream_hashes_incrementally(tmp_path: Path) -> None:
    store = ContentAddressedFileStore(tmp_path / "files")
    payload = b"streamed upload bytes" * 100
    staged = store.stage_stream(io.BytesIO(payload), "upload.md", chunk_size=16)
    assert staged.content_hash == hashlib.sha256(payload).hexdigest()
    assert staged.size == len(payload)
    stored = store.finalize(staged, "upload.md")
    assert stored.path.read_bytes() == payload
    assert _part_files(store.root) == []


@pytest.mark.parametrize(
    "bad_name",
    ["../evil.txt", "sub/evil.txt", "..\\evil.txt", "/abs/evil.txt", "", "  "],
)
def test_traversal_and_unsafe_filenames_rejected(tmp_path: Path, bad_name: str) -> None:
    store = ContentAddressedFileStore(tmp_path / "files")
    source = tmp_path / "ok.txt"
    source.write_bytes(b"data")
    with pytest.raises(ValueError):
        validate_original_filename(bad_name)
    with pytest.raises(ValueError):
        store.stage_path(source, bad_name)
    assert _part_files(store.root) == []


def test_unsupported_extension_rejected_without_temp_leftovers(tmp_path: Path) -> None:
    store = ContentAddressedFileStore(tmp_path / "files")
    source = tmp_path / "evil.exe"
    source.write_bytes(b"MZ")
    with pytest.raises(ValueError, match="unsupported file extension"):
        store.stage_path(source, "evil.exe")
    assert _part_files(store.root) == []
    assert not (store.root / "65").exists()  # nothing content-addressed was stored


def test_missing_source_rejected(tmp_path: Path) -> None:
    store = ContentAddressedFileStore(tmp_path / "files")
    with pytest.raises(ValueError, match="not a regular file"):
        store.stage_path(tmp_path / "missing.txt", "missing.txt")


class _ExplodingStream:
    """Binary stream that yields one block then fails mid-read."""

    def __init__(self) -> None:
        self._calls = 0

    def read(self, size: int = -1) -> bytes:
        self._calls += 1
        if self._calls == 1:
            return b"partial"
        raise RuntimeError("stream exploded")


def test_stage_stream_failure_cleans_temp_file(tmp_path: Path) -> None:
    store = ContentAddressedFileStore(tmp_path / "files")
    with pytest.raises(RuntimeError, match="stream exploded"):
        store.stage_stream(_ExplodingStream(), "broken.txt")  # type: ignore[arg-type]
    assert _part_files(store.root) == []
    assert list(store.temp_dir.iterdir()) == []


def test_path_for_refuses_traversal(tmp_path: Path) -> None:
    store = ContentAddressedFileStore(tmp_path / "files")
    with pytest.raises(ValueError, match="unsafe"):
        store.path_for("../secret.txt")
    with pytest.raises(ValueError, match="unsafe"):
        store.path_for("/etc/passwd")

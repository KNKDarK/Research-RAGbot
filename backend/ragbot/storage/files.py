"""Content-addressed local file storage (Phase 2 import).

Files are staged to ``<files>/.tmp`` while their SHA-256 is computed
incrementally (never whole-file in memory), then finalized to
``<files>/ab/cd/<full-sha256><ext>`` — the README's content-hash
layout. Staged temp files are removed on every path (success,
duplicate, and failure). Original filename safety is *rejected*, not
silently sanitized: names with directory components or control
characters never reach the store.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "ContentAddressedFileStore",
    "StagedFile",
    "StoredFile",
    "calculate_sha256",
    "validate_original_filename",
    "validate_supported_extension",
]

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".txt", ".md", ".markdown"})
_CHUNK_SIZE = 1024 * 1024


def validate_original_filename(original_filename: str) -> str:
    """Return the bare filename or raise ``ValueError`` (traversal-safe)."""
    name = original_filename.strip()
    if not name:
        raise ValueError("original filename must be a non-empty string")
    if any(ord(char) < 32 for char in name):
        raise ValueError(f"original filename contains control characters: {name!r}")
    if "/" in name or "\\" in name or name in {".", ".."} or Path(name).name != name:
        raise ValueError(
            "original filename must be a bare filename without directory "
            f"components, got {original_filename!r}"
        )
    return name


def validate_supported_extension(original_filename: str) -> str:
    """Return the lower-cased supported extension or raise ``ValueError``."""
    suffix = Path(original_filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"unsupported file extension {suffix or '(none)'!r} for "
            f"{original_filename!r}; supported extensions: {supported}"
        )
    return suffix


def calculate_sha256(path: Path, *, chunk_size: int = _CHUNK_SIZE) -> str:
    """SHA-256 of ``path`` computed incrementally in ``chunk_size`` reads."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in _read_blocks(handle, chunk_size):
            digest.update(block)
    return digest.hexdigest()


def _read_blocks(stream: BinaryIO, chunk_size: int) -> Iterator[bytes]:
    while True:
        block = stream.read(chunk_size)
        if not block:
            return
        yield block


@dataclass(frozen=True)
class StagedFile:
    temp_path: Path
    content_hash: str
    size: int
    extension: str


@dataclass(frozen=True)
class StoredFile:
    content_hash: str
    relative_path: str
    path: Path
    size: int
    created: bool


class ContentAddressedFileStore:
    """Stores originals by content hash under one configured root."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def temp_dir(self) -> Path:
        return self._root / ".tmp"

    def path_for(self, relative_path: str) -> Path:
        """Resolve a stored relative path, refusing traversal outside root."""
        candidate = Path(relative_path)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError(f"unsafe stored relative path: {relative_path!r}")
        return self._root / candidate

    # -- staging ---------------------------------------------------------------

    def stage_path(
        self, source: Path, original_filename: str, *, chunk_size: int = _CHUNK_SIZE
    ) -> StagedFile:
        """Copy ``source`` to a temp file, hashing incrementally."""
        name = validate_original_filename(original_filename)
        extension = validate_supported_extension(name)
        source_path = Path(source)
        if not source_path.is_file():
            raise ValueError(f"source path is not a regular file: {source_path!s}")
        temp_path = self._new_temp_path()
        digest = hashlib.sha256()
        size = 0
        try:
            with source_path.open("rb") as src, temp_path.open("wb") as dst:
                for block in _read_blocks(src, chunk_size):
                    digest.update(block)
                    dst.write(block)
                    size += len(block)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
        return StagedFile(
            temp_path=temp_path,
            content_hash=digest.hexdigest(),
            size=size,
            extension=extension,
        )

    def stage_stream(
        self, stream: BinaryIO, original_filename: str, *, chunk_size: int = _CHUNK_SIZE
    ) -> StagedFile:
        """Stage an uploaded stream, hashing incrementally as it is written."""
        name = validate_original_filename(original_filename)
        extension = validate_supported_extension(name)
        temp_path = self._new_temp_path()
        digest = hashlib.sha256()
        size = 0
        try:
            with temp_path.open("wb") as dst:
                for block in _read_blocks(stream, chunk_size):
                    digest.update(block)
                    dst.write(block)
                    size += len(block)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
        return StagedFile(
            temp_path=temp_path,
            content_hash=digest.hexdigest(),
            size=size,
            extension=extension,
        )

    # -- finalize / cleanup ------------------------------------------------------

    def finalize(self, staged: StagedFile, original_filename: str) -> StoredFile:
        """Move a staged file to its content-addressed destination.

        If the destination already exists (exact duplicate), the staged
        temp is discarded and the existing file is returned with
        ``created=False``. The temp file never survives this call.
        """
        validate_original_filename(original_filename)
        extension = validate_supported_extension(original_filename)
        if extension != staged.extension:
            staged_temp_cleanup = staged.temp_path
            staged_temp_cleanup.unlink(missing_ok=True)
            raise ValueError(
                "staged extension does not match original filename extension"
            )
        digest = staged.content_hash
        destination = self._root / digest[:2] / digest[2:4] / f"{digest}{extension}"
        try:
            if destination.exists():
                if destination.stat().st_size != staged.size:
                    raise OSError(
                        "content-address collision: existing file for hash "
                        f"{digest} has a different size"
                    )
                return StoredFile(
                    content_hash=digest,
                    relative_path=destination.relative_to(self._root).as_posix(),
                    path=destination,
                    size=staged.size,
                    created=False,
                )
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged.temp_path, destination)
            return StoredFile(
                content_hash=digest,
                relative_path=destination.relative_to(self._root).as_posix(),
                path=destination,
                size=staged.size,
                created=True,
            )
        finally:
            staged.temp_path.unlink(missing_ok=True)

    def import_path(
        self, source: Path, original_filename: str | None = None
    ) -> StoredFile:
        """Stage + finalize a local file in one call."""
        name = original_filename or Path(source).name
        staged = self.stage_path(Path(source), name)
        return self.finalize(staged, name)

    def discard(self, staged: StagedFile) -> None:
        """Remove a staged temp file (duplicate-import path)."""
        staged.temp_path.unlink(missing_ok=True)

    def _new_temp_path(self) -> Path:
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        return self.temp_dir / f"{uuid.uuid4().hex}.part"

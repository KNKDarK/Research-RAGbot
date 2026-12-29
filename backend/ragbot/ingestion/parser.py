"""Document parser contract and Phase 2 implementations.

Contract: ``parse(path) -> list[ParsedBlock]`` with page-aware,
section-aware blocks. ``ParsedBlock.page_start/page_end`` are 1-based
(``None`` for pageless text sources); ``section_title`` carries the
nearest preceding heading where the source has headings.

Implemented now:

* TXT / Markdown — UTF-8 text, ATX-style ``#`` headings preserved as
  section titles (a plain TXT file without headings is one block).
* PDF fast path — PyMuPDF (``fitz``), one block per non-empty page.

Explicit boundaries (never silent fake success):

* **Docling** structured parsing is *defined but unavailable*:
  :class:`DoclingDocumentParser` raises :class:`ParserUnavailableError`
  explaining it is not installed/configured; it is not in the default
  registry, so the fast path never depends on it.
* **OCR is unavailable**: a PDF with no extractable text fails with an
  actionable error saying so, instead of pretending to read scans.

Empty/unusable extraction always raises :class:`ParserError` with a
remedy-oriented message; the worker isolates it to that document.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "KNOWN_PARSER_VERSIONS",
    "DoclingDocumentParser",
    "DocumentParser",
    "MarkdownDocumentParser",
    "ParsedBlock",
    "ParserError",
    "ParserUnavailableError",
    "PyMuPDFDocumentParser",
    "TextDocumentParser",
    "get_parser",
    "parse_document_file",
]

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


class ParserError(ValueError):
    """Extraction failed in an actionable, document-specific way."""


class ParserUnavailableError(ParserError):
    """The requested parser is not installed/configured (explicit boundary)."""


@dataclass(frozen=True)
class ParsedBlock:
    text: str
    page_start: int | None = None
    page_end: int | None = None
    section_title: str | None = None


@runtime_checkable
class DocumentParser(Protocol):
    name: str
    version: str
    extensions: frozenset[str]

    def parse(self, path: Path) -> list[ParsedBlock]:
        """Extract structured blocks from the file at ``path``."""
        ...


def _split_by_headings(text: str) -> list[ParsedBlock]:
    """Split text at ATX headings; heading lines stay in their block text."""
    blocks: list[ParsedBlock] = []
    current_title: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        joined = "\n".join(current_lines).strip()
        if joined:
            blocks.append(ParsedBlock(text=joined, section_title=current_title))

    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            flush()
            current_lines = []
            current_title = match.group(2).strip()
        current_lines.append(line)
    flush()
    return blocks


def _read_utf8_text(path: Path, *, kind: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ParserError(
            f"{kind} file {Path(path).name!r} is not valid UTF-8 text; "
            "convert it to UTF-8 and import again"
        ) from exc
    except OSError as exc:
        raise ParserError(f"could not read {Path(path).name!r}: {exc}") from exc


class TextDocumentParser:
    name = "txt"
    version = "txt-v1"
    extensions = frozenset({".txt"})

    def parse(self, path: Path) -> list[ParsedBlock]:
        text = _read_utf8_text(path, kind="TXT")
        blocks = _split_by_headings(text)
        if not blocks:
            raise ParserError(
                f"TXT file {Path(path).name!r} contains no text; "
                "import a non-empty UTF-8 text file"
            )
        return blocks


class MarkdownDocumentParser:
    name = "markdown"
    version = "markdown-v1"
    extensions = frozenset({".md", ".markdown"})

    def parse(self, path: Path) -> list[ParsedBlock]:
        text = _read_utf8_text(path, kind="Markdown")
        blocks = _split_by_headings(text)
        if not blocks:
            raise ParserError(
                f"Markdown file {Path(path).name!r} contains no text; "
                "import a non-empty UTF-8 Markdown file"
            )
        return blocks


class PyMuPDFDocumentParser:
    """Fast path for ordinary digital PDFs: one block per non-empty page."""

    name = "pymupdf"
    version = "pymupdf-v1"
    extensions = frozenset({".pdf"})

    def parse(self, path: Path) -> list[ParsedBlock]:
        fitz: Any
        try:
            import pymupdf as fitz  # pylint: disable=import-outside-toplevel
        except ImportError as exc:
            raise ParserUnavailableError(
                "PyMuPDF is not installed, so PDF parsing is unavailable; "
                "install the backend dependencies (pymupdf) and retry"
            ) from exc
        pdf_path = Path(path)
        try:
            document = fitz.open(pdf_path)
        except Exception as exc:  # fitz raises several concrete types
            raise ParserError(
                f"could not open PDF {pdf_path.name!r} (malformed, encrypted, "
                f"or not a PDF): {exc}"
            ) from exc
        blocks: list[ParsedBlock] = []
        try:
            if document.needs_pass:
                raise ParserError(
                    f"PDF {pdf_path.name!r} is password-protected; "
                    "remove encryption and import again"
                )
            pages: Any = document
            for index, page in enumerate(pages, start=1):
                text = page.get_text("text").strip()
                if text:
                    blocks.append(
                        ParsedBlock(text=text, page_start=index, page_end=index)
                    )
        except ParserError:
            raise
        except Exception as exc:
            raise ParserError(
                f"PyMuPDF failed while extracting text from {pdf_path.name!r}: {exc}"
            ) from exc
        finally:
            document.close()
        if not blocks:
            raise ParserError(
                f"PDF {pdf_path.name!r} yielded no extractable text (it may be "
                "a scanned/image PDF). OCR is not available in this phase; "
                "re-import a digital PDF with a text layer or an accessible "
                "text version"
            )
        return blocks


class DoclingDocumentParser:
    """Structured-layout PDF path boundary — intentionally unavailable.

    Docling is not a Phase 2 dependency. This class exists so the
    contract and failure mode are explicit (callers get an actionable
    :class:`ParserUnavailableError`, never a stub pretending to parse)
    and so a later phase can implement it behind the same protocol.
    """

    name = "docling"
    version = "docling-v1"
    extensions = frozenset({".pdf"})

    def parse(self, path: Path) -> list[ParsedBlock]:
        raise ParserUnavailableError(
            "Docling structured parsing is not installed/configured in this "
            "phase; PDFs use the PyMuPDF fast path instead (pass "
            "parser='pymupdf' explicitly, or install/configure Docling in a "
            "later phase)"
        )


_DEFAULT_PARSERS: dict[str, DocumentParser] = {}


def _register(parser: DocumentParser) -> None:
    for extension in parser.extensions:
        _DEFAULT_PARSERS[extension] = parser


_register(TextDocumentParser())
_register(MarkdownDocumentParser())
_register(PyMuPDFDocumentParser())
# Docling is deliberately NOT registered: see class docstring.

# Versions of the parsers that can produce chunks today. Recorded in
# the Phase 3 index fingerprint: a parser change alters chunk text, so
# it is a re-chunking (not merely re-embedding) compatibility break.
KNOWN_PARSER_VERSIONS: tuple[str, ...] = tuple(
    sorted({parser.version for parser in _DEFAULT_PARSERS.values()})
)


def get_parser(
    path_or_name: str | Path,
    *,
    registry: dict[str, DocumentParser] | None = None,
) -> DocumentParser:
    """Select a parser by file extension (or explicit parser name).

    ``path_or_name`` may be a filename/path (matched by suffix) or one
    of the registered parser names (``txt``, ``markdown``, ``pymupdf``).
    The unavailable Docling boundary is reachable by name ``docling``
    only so its explicit error surfaces; it is never auto-selected.
    """
    registry = _DEFAULT_PARSERS if registry is None else registry
    candidate = str(path_or_name)
    suffix = Path(candidate).suffix.lower()
    if suffix in registry:
        return registry[suffix]
    for parser in registry.values():
        if candidate == parser.name:
            return parser
    if candidate == "docling":
        return DoclingDocumentParser()
    supported = ", ".join(sorted(registry))
    raise ParserError(
        f"no parser registered for {candidate!r}; supported extensions: {supported}"
    )


def parse_document_file(
    path: Path,
    *,
    parser_name: str | None = None,
    registry: dict[str, DocumentParser] | None = None,
) -> tuple[list[ParsedBlock], str]:
    """Parse ``path`` and return ``(blocks, parser_version)``."""
    parser = (
        get_parser(parser_name, registry=registry)
        if parser_name is not None
        else get_parser(path, registry=registry)
    )
    return parser.parse(Path(path)), parser.version

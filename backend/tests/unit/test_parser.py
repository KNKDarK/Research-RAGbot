"""Parser contract tests: TXT/Markdown, PyMuPDF multi-page, boundaries."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragbot.ingestion.parser import (
    DoclingDocumentParser,
    MarkdownDocumentParser,
    ParserError,
    ParserUnavailableError,
    TextDocumentParser,
    get_parser,
    parse_document_file,
)


def _write_pdf(path: Path, pages: list[str]) -> Path:
    import pymupdf

    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_text((72, 72), text)
    document.save(path)
    document.close()
    return path


def test_txt_parses_as_single_block_when_no_headings(tmp_path: Path) -> None:
    source = tmp_path / "notes.txt"
    source.write_text("first line\nsecond line\n", encoding="utf-8")
    blocks = TextDocumentParser().parse(source)
    assert len(blocks) == 1
    assert "first line" in blocks[0].text
    assert blocks[0].page_start is None
    assert blocks[0].section_title is None


def test_markdown_preserves_headings_as_sections(tmp_path: Path) -> None:
    source = tmp_path / "paper.md"
    source.write_text(
        "# Introduction\nIntro body.\n\n## Methods\nMethod body.\n",
        encoding="utf-8",
    )
    blocks = MarkdownDocumentParser().parse(source)
    assert [block.section_title for block in blocks] == ["Introduction", "Methods"]
    assert "# Introduction" in blocks[0].text
    assert "Method body." in blocks[1].text


@pytest.mark.parametrize("content", ["", "   \n\n  \n"])
def test_empty_text_fails_actionably(tmp_path: Path, content: str) -> None:
    source = tmp_path / "empty.txt"
    source.write_text(content, encoding="utf-8")
    with pytest.raises(ParserError, match="no text"):
        TextDocumentParser().parse(source)


def test_invalid_utf8_fails_actionably(tmp_path: Path) -> None:
    source = tmp_path / "bad.txt"
    source.write_bytes(b"\xff\xfe not utf-8")
    with pytest.raises(ParserError, match="UTF-8"):
        TextDocumentParser().parse(source)


def test_multipage_pdf_has_verifiable_page_metadata(tmp_path: Path) -> None:
    source = _write_pdf(
        tmp_path / "multi.pdf",
        ["Alpha page one marker", "Beta page two marker", "Gamma page three marker"],
    )
    blocks, version = parse_document_file(source)
    assert version == "pymupdf-v1"
    assert [(b.page_start, b.page_end) for b in blocks] == [(1, 1), (2, 2), (3, 3)]
    assert "Alpha page one" in blocks[0].text
    assert "Beta page two" in blocks[1].text
    assert "Gamma page three" in blocks[2].text


def test_blank_pdf_fails_and_says_ocr_unavailable(tmp_path: Path) -> None:
    import pymupdf

    source = tmp_path / "blank.pdf"
    document = pymupdf.open()
    document.new_page()  # one page, no text layer (scanned-image stand-in)
    document.save(source)
    document.close()
    with pytest.raises(ParserError, match="OCR is not available"):
        parse_document_file(source)


def test_malformed_pdf_fails_actionably(tmp_path: Path) -> None:
    source = tmp_path / "broken.pdf"
    source.write_bytes(b"this is not a pdf at all")
    with pytest.raises(ParserError, match="could not open PDF"):
        parse_document_file(source)


def test_docling_boundary_is_explicitly_unavailable(tmp_path: Path) -> None:
    source = _write_pdf(tmp_path / "paper.pdf", ["some text"])
    with pytest.raises(ParserUnavailableError, match="Docling.*not installed"):
        DoclingDocumentParser().parse(source)
    # Reachable by explicit name only; the default PDF path stays PyMuPDF.
    assert get_parser("docling").name == "docling"
    assert get_parser(source).name == "pymupdf"
    with pytest.raises(ParserUnavailableError):
        parse_document_file(source, parser_name="docling")


def test_unsupported_extension_has_no_registered_parser(tmp_path: Path) -> None:
    with pytest.raises(ParserError, match="no parser registered"):
        get_parser(tmp_path / "slides.docx")

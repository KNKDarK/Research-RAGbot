"""Phase 2 ingestion: import, parsing, chunking, durable worker.

No embeddings, indexing, generation, or GPU work lives here — those
are later phases. A processed document ends in ``awaiting_indexing``.
"""

from ragbot.ingestion.chunking import CHUNKER_VERSION, chunk_blocks
from ragbot.ingestion.import_service import DocumentImportService, ImportResult
from ragbot.ingestion.parser import (
    DocumentParser,
    MarkdownDocumentParser,
    ParsedBlock,
    ParserError,
    ParserUnavailableError,
    PyMuPDFDocumentParser,
    TextDocumentParser,
    get_parser,
    parse_document_file,
)
from ragbot.ingestion.worker import IngestionWorker

__all__ = [
    "CHUNKER_VERSION",
    "DocumentImportService",
    "DocumentParser",
    "ImportResult",
    "IngestionWorker",
    "MarkdownDocumentParser",
    "ParsedBlock",
    "ParserError",
    "ParserUnavailableError",
    "PyMuPDFDocumentParser",
    "TextDocumentParser",
    "chunk_blocks",
    "get_parser",
    "parse_document_file",
]

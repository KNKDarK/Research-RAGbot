"""Index administration CLI (Phase 3): activation, rebuild, status.

Usage:
    python -m ragbot.index_admin activate            # initial activation (idempotent)
    python -m ragbot.index_admin rebuild             # explicit re-embedding rebuild
    python -m ragbot.index_admin status              # JSON operational status
    python -m ragbot.index_admin clear-maintenance   # operator escape hatch

These commands are deliberately separate from the worker and the API:
activation/rebuild are explicit operator actions (rebuild runs in
maintenance mode, pausing indexing claims, and is a minutes-long
background-style job, not a request). ``status`` is read-only — it
reports state (including pending activations) but never mutates;
workers reconcile interrupted activations at startup.

Exit codes: 0 success; 1 operational failure (JSON error on stderr);
2 usage/argument errors (argparse). Nothing here downloads models:
activation/rebuild need Ollama serving the configured embedding model
already (pull it yourself with ``ollama pull bge-m3`` if desired).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any

from ragbot.config import Settings
from ragbot.ingestion.indexing import IndexingService
from ragbot.providers.ollama import OllamaClient
from ragbot.providers.qdrant import QdrantVectorIndex
from ragbot.storage.database import Database

logger = logging.getLogger("ragbot.index_admin")


def _build_service(settings: Settings) -> IndexingService:
    database = Database(settings.resolved_database_path)
    database.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    embedder = OllamaClient(settings, timeout=settings.embedding_timeout_seconds)
    vector_index = QdrantVectorIndex(settings, timeout=settings.qdrant_timeout_seconds)
    return IndexingService(database, settings, embedder, vector_index)


def _manifest_summary(manifest: Any) -> dict[str, Any]:
    return {
        "index_version": manifest.index_version,
        "collection_name": manifest.collection_name,
        "embedding_model": manifest.embedding_model,
        "vector_dimension": manifest.vector_dimension,
        "status": manifest.status.value,
        "document_count": manifest.document_count,
        "vector_count": manifest.vector_count,
        "activated_at": manifest.activated_at,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragbot.index_admin")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("activate", help="initial index activation (idempotent)")
    subparsers.add_parser("rebuild", help="explicit re-embedding rebuild")
    subparsers.add_parser("status", help="print operational index status as JSON")
    subparsers.add_parser(
        "clear-maintenance",
        help="clear rebuild maintenance mode (operator escape hatch)",
    )
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stderr,
    )
    try:
        service = _build_service(settings)
        if args.command == "activate":
            manifest = service.ensure_active_index()
            print(json.dumps({"activated": _manifest_summary(manifest)}, indent=2))
            return 0
        if args.command == "rebuild":
            summary = service.rebuild_index()
            print(json.dumps({"rebuild": summary}, indent=2))
            return 0
        if args.command == "status":
            print(json.dumps({"status": service.index_status()}, indent=2))
            return 0
        # clear-maintenance
        was_enabled = service.maintenance_enabled()
        service.set_maintenance(False)
        print(
            json.dumps(
                {
                    "maintenance_mode": False,
                    "was_enabled": was_enabled,
                    "note": (
                        "If a rebuild was interrupted after the alias switch, "
                        "the next worker start reconciles activation; clearing "
                        "maintenance manually only re-enables indexing claims."
                    ),
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI boundary: any failure -> JSON + exit 1
        print(
            json.dumps({"error": {"type": type(exc).__name__, "message": str(exc)}}),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

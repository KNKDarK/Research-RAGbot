"""Live evaluation honesty tests (Phase 5A, opt-in servers).

The closed-port test runs everywhere: with no embedded bundle/Qdrant
and an empty (but existing) database, ``--mode live`` must fail every
query honestly (``index_unavailable``), never report zero retrieval,
and record the environment as unverified/unavailable.

The probe test self-skips when the configured servers are not
reachable; a skip is NOT live verification of anything.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragbot.config import Settings
from ragbot.evaluate import main
from ragbot.providers.qdrant import QdrantVectorIndex
from ragbot.storage.database import Database

BACKEND_DIR = Path(__file__).resolve().parents[2]


def _emitted_dataset(tmp_path: Path) -> Path:
    dataset_path = tmp_path / "smoke-dataset.json"
    code = main(
        [
            "--output",
            str(tmp_path / "seed.json"),
            "--emit-dataset",
            str(dataset_path),
        ]
    )
    assert code == 0
    return dataset_path


def _empty_db(tmp_path: Path) -> Path:
    data_root = tmp_path / "data"
    Database(data_root / "ragbot.sqlite3").initialize(
        files_dir=data_root / "files", runtime_dir=data_root / "runtime"
    )
    return data_root


def test_live_mode_closed_ports_fail_honestly(tmp_path, monkeypatch) -> None:
    dataset_path = _emitted_dataset(tmp_path)
    data_root = _empty_db(tmp_path)
    monkeypatch.setenv("RAG_APP_DATA_DIR", str(data_root))
    monkeypatch.setenv("RAG_RUNTIME_BUNDLE_DIR", str(tmp_path / "no-bundle-here"))
    monkeypatch.setenv("RAG_QDRANT_URL", "http://127.0.0.1:63999")

    output = tmp_path / "live-report.json"
    code = main(
        [
            "--mode",
            "live",
            "--allow-live",
            "--dataset",
            str(dataset_path),
            "--output",
            str(output),
        ]
    )
    assert code == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["execution_mode"] == "live"
    assert report["summary"]["evaluated_query_count"] == 0
    assert report["summary"]["failed_query_count"] == 8
    assert {e["code"] for e in report["errors"]} == {"index_unavailable"}
    env = report["environment_verification"]
    assert env["mode"] == "live"
    assert env["embedding"] in {"blocked", "unavailable", "error"}
    assert env["qdrant"] in {"unavailable", "error"}
    # No fake "verified" claims without a reachable server.
    assert "verified" not in {env["embedding"], env["qdrant"]}


def test_live_servers_probe_reporting(tmp_path, monkeypatch) -> None:
    settings = Settings.from_env()
    from tests.integration.embedded_live import require_embedding_bundle

    embedder = require_embedding_bundle(settings)
    embedder.close()
    qdrant = QdrantVectorIndex(settings, timeout=2.0)
    try:
        up = bool(qdrant.is_available())
    except Exception:  # noqa: BLE001 - availability probe; skip is honest
        up = False
    if not up:
        pytest.skip(
            "Qdrant not reachable at configured URL "
            f"({settings.qdrant_url}); "
            "live probe reporting unverified in this environment"
        )

    dataset_path = _emitted_dataset(tmp_path)
    data_root = _empty_db(tmp_path)
    monkeypatch.setenv("RAG_APP_DATA_DIR", str(data_root))
    output = tmp_path / "live-report.json"
    code = main(
        [
            "--mode",
            "live",
            "--allow-live",
            "--dataset",
            str(dataset_path),
            "--output",
            str(output),
        ]
    )
    # Empty database has no active index: queries fail honestly, but
    # infrastructure probes must report the reachable servers.
    assert code == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    env = report["environment_verification"]
    assert env["embedding"] == "verified"
    assert env["qdrant"] == "verified"
    assert report["summary"]["evaluated_query_count"] == 0

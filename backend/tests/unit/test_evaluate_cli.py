"""Evaluation CLI tests (Phase 5A): modes, guards, exit codes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragbot.evaluate import main
from ragbot.storage.database import Database


def _run_fakes(tmp_path: Path, name: str = "report.json") -> tuple[int, dict]:
    output = tmp_path / name
    code = main(["--output", str(output)])
    assert code == 0
    return code, json.loads(output.read_text(encoding="utf-8"))


def test_fakes_run_writes_report(tmp_path) -> None:
    _, report = _run_fakes(tmp_path)
    assert report["execution_mode"] == "fakes"
    assert report["dataset"]["name"] == "smoke-suite"
    assert report["dataset"]["synthetic"] is True
    assert report["summary"]["failed_query_count"] == 0
    assert report["summary"]["chunk_recall@6"] == 1.0
    assert report["environment_verification"]["embedding"] == "not_applicable"
    assert report["active_index"]["index_version"]


def test_fakes_run_rejects_dataset_argument(tmp_path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "--mode",
                "fakes",
                "--dataset",
                str(tmp_path / "d.json"),
                "--output",
                str(tmp_path / "r.json"),
            ]
        )
    assert excinfo.value.code == 2


def test_live_and_sqlite_require_allow_live_flag(tmp_path) -> None:
    for mode in ("live", "sqlite"):
        with pytest.raises(SystemExit) as excinfo:
            main(
                [
                    "--mode",
                    mode,
                    "--dataset",
                    str(tmp_path / "d.json"),
                    "--output",
                    str(tmp_path / "r.json"),
                ]
            )
        assert excinfo.value.code == 2


def test_sqlite_mode_refuses_to_create_missing_database(tmp_path, monkeypatch) -> None:
    _, report = _run_fakes(tmp_path, "seed.json")
    assert report["dataset"]["name"] == "smoke-suite"
    dataset_path = tmp_path / "emitted.json"
    code = main(
        [
            "--output",
            str(tmp_path / "again.json"),
            "--emit-dataset",
            str(dataset_path),
        ]
    )
    assert code == 0
    assert dataset_path.exists()

    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    monkeypatch.setenv("RAG_APP_DATA_DIR", str(empty_root))
    output = tmp_path / "sqlite-report.json"
    code = main(
        [
            "--mode",
            "sqlite",
            "--allow-live",
            "--dataset",
            str(dataset_path),
            "--output",
            str(output),
        ]
    )
    assert code == 1
    assert not (empty_root / "ragbot.sqlite3").exists()
    assert not output.exists()


def test_sqlite_mode_with_empty_database_fails_every_query_honestly(
    tmp_path, monkeypatch
) -> None:
    dataset_path = tmp_path / "emitted.json"
    assert (
        main(
            [
                "--output",
                str(tmp_path / "seed.json"),
                "--emit-dataset",
                str(dataset_path),
            ]
        )
        == 0
    )
    data_root = tmp_path / "data"
    database = Database(data_root / "ragbot.sqlite3")
    database.initialize(
        files_dir=data_root / "files", runtime_dir=data_root / "runtime"
    )
    monkeypatch.setenv("RAG_APP_DATA_DIR", str(data_root))
    monkeypatch.setenv("RAG_QDRANT_URL", "http://127.0.0.1:63999")
    monkeypatch.setenv("RAG_RUNTIME_BUNDLE_DIR", str(tmp_path / "no-bundle"))

    output = tmp_path / "report.json"
    code = main(
        [
            "--mode",
            "sqlite",
            "--allow-live",
            "--dataset",
            str(dataset_path),
            "--output",
            str(output),
        ]
    )
    assert code == 1  # all queries failed: no active index in the empty DB
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["execution_mode"] == "sqlite"
    assert report["summary"]["failed_query_count"] == 8
    assert report["summary"]["evaluated_query_count"] == 0
    assert all(q["status"] == "failed" for q in report["queries"])
    assert {e["code"] for e in report["errors"]} == {"index_unavailable"}
    # Read-only wrt the (empty) production state: still no documents.
    with database.connection() as conn:
        count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        manifests = conn.execute("SELECT COUNT(*) FROM index_manifests").fetchone()[0]
    assert count == 0
    assert manifests == 0


def test_compare_subcommand_and_run_baseline(tmp_path) -> None:
    _, first = _run_fakes(tmp_path, "first.json")
    _, second = _run_fakes(tmp_path, "second.json")
    comparison_path = tmp_path / "comparison.json"
    code = main(
        [
            "compare",
            "--baseline",
            str(tmp_path / "first.json"),
            "--current",
            str(tmp_path / "second.json"),
            "--output",
            str(comparison_path),
        ]
    )
    assert code == 0
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    assert comparison["verdict"] == "comparable"

    # run --baseline writes both artifacts.
    third = tmp_path / "third.json"
    run_comparison = tmp_path / "run-comparison.json"
    code = main(
        [
            "--output",
            str(third),
            "--baseline",
            str(tmp_path / "first.json"),
            "--comparison-output",
            str(run_comparison),
            "--threshold",
            "chunk_recall@6=0.1",
        ]
    )
    assert code == 0
    assert json.loads(run_comparison.read_text())
    assert first["dataset"]["content_hash"] == second["dataset"]["content_hash"]


def test_baseline_without_comparison_output_is_usage_error(tmp_path) -> None:
    _run_fakes(tmp_path, "seed.json")
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "--output",
                str(tmp_path / "r.json"),
                "--baseline",
                str(tmp_path / "seed.json"),
            ]
        )
    assert excinfo.value.code == 2


def test_compare_missing_file_returns_one(tmp_path) -> None:
    code = main(
        [
            "compare",
            "--baseline",
            str(tmp_path / "missing.json"),
            "--current",
            str(tmp_path / "also-missing.json"),
            "--output",
            str(tmp_path / "c.json"),
        ]
    )
    assert code == 1


def test_invalid_threshold_is_usage_error(tmp_path) -> None:
    _, _report = _run_fakes(tmp_path, "seed.json")
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "compare",
                "--baseline",
                str(tmp_path / "seed.json"),
                "--current",
                str(tmp_path / "seed.json"),
                "--output",
                str(tmp_path / "c.json"),
                "--threshold",
                "nonsense=1",
            ]
        )
    assert excinfo.value.code == 2


def test_invalid_dataset_returns_one_without_report(tmp_path, monkeypatch) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format_version": 99}), encoding="utf-8")
    monkeypatch.setenv("RAG_APP_DATA_DIR", str(tmp_path / "data"))
    output = tmp_path / "r.json"
    code = main(
        [
            "--mode",
            "sqlite",
            "--allow-live",
            "--dataset",
            str(bad),
            "--output",
            str(output),
        ]
    )
    assert code == 1
    assert not output.exists()

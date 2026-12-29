"""index_admin CLI smoke tests (real subprocess, no services listening).

Ports 127.0.0.1:1 (discard) are used so behaviour is deterministic on
any machine: activation must fail cleanly without creating state,
status must still answer.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]


def _run(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.update(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_RUNTIME_BUNDLE_DIR": str(tmp_path / "no-bundle"),
            "RAG_QDRANT_URL": "http://127.0.0.1:1",
            "RAG_QDRANT_TIMEOUT_SECONDS": "1",
            "RAG_EMBEDDING_TIMEOUT_SECONDS": "1",
        }
    )
    return subprocess.run(
        [sys.executable, "-m", "ragbot.index_admin", *args],
        cwd=BACKEND_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_cli_status_answers_without_services(tmp_path: Path) -> None:
    result = _run(tmp_path, "status")
    assert result.returncode == 0
    body = json.loads(result.stdout)
    assert body["status"]["active"] is None
    assert body["status"]["qdrant_reachable"] is False


def test_cli_activate_fails_cleanly_when_providers_unreachable(
    tmp_path: Path,
) -> None:
    result = _run(tmp_path, "activate")
    assert result.returncode == 1
    error = json.loads(result.stderr.strip().splitlines()[-1])
    assert "error" in error
    # No half-created state: a subsequent status still shows no active index.
    status = _run(tmp_path, "status")
    assert status.returncode == 0
    assert json.loads(status.stdout)["status"]["active"] is None

"""Phase 5 production-tree sweeps (textual, deterministic).

Pins the migration's structural guarantees directly against the
production source tree: no shell execution, no Ollama/LM Studio
residue beyond three historical comments, no collection deletion
outside its documented definition sites, subprocess ownership
confined to the supervisor, no fake fallbacks in serving paths,
and offline-only embedding loader settings.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "ragbot"


def _py_files(*subdirs: str) -> list[Path]:
    files: list[Path] = []
    for sub in subdirs or ("",):
        base = ROOT / sub if sub else ROOT
        files.extend(sorted(base.rglob("*.py")))
    return files


def _hits(pattern: str, files: list[Path]) -> list[tuple[str, int, str]]:
    regex = re.compile(pattern)
    found: list[tuple[str, int, str]] = []
    for path in files:
        rel = str(path.relative_to(ROOT))
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if regex.search(line):
                found.append((rel, lineno, line.strip()))
    return found


def test_no_shell_execution_anywhere() -> None:
    assert _hits(r"shell\s*=\s*True", _py_files()) == []
    assert _hits(r"\bos\.system\s*\(|\bos\.popen\s*\(", _py_files()) == []


def test_ollama_only_in_three_historical_comments() -> None:
    hits = _hits(r"[Oo]llama", _py_files())
    files = {rel for rel, _line, _text in hits}
    # Exactly the three known historical prose mentions — any new
    # code-level Ollama reference anywhere in production fails here.
    assert files == {
        "config.py",
        "providers/embedding.py",
        "runtime/profiles.py",
    }
    # Every hit must live in a comment or docstring line: no hit
    # line may be an assignment, import, definition, or call.
    for rel, lineno, text in hits:
        assert not re.match(r"(class|def|import|from)\b", text), (rel, lineno, text)
        assert not re.match(r"[A-Za-z_][\w.]*\s*=[^=]", text), (rel, lineno, text)
        assert "OLLAMA" not in text and "ollama(" not in text.lower()


def test_no_lm_studio_or_legacy_ports() -> None:
    assert _hits(r"lm[\s_-]*studio", _py_files()) == []
    assert _hits(r"11434", _py_files()) == []
    assert _hits(r":1234\b", _py_files()) == []


def test_delete_collection_confined_to_definitions() -> None:
    hits = _hits(r"delete_collection\s*\(", _py_files())
    allowed = {"providers/qdrant.py", "evaluation/smoke.py"}
    for rel, _lineno, text in hits:
        assert rel in allowed, (rel, text)
        assert text.startswith("def delete_collection"), (rel, text)
    serving = _py_files("retrieval", "generation", "api", "runtime", "ingestion")
    assert _hits(r"delete_collection", serving) == []


def test_popen_confined_to_supervisor() -> None:
    hits = _hits(r"\bPopen\s*\(", _py_files())
    for rel, _lineno, text in hits:
        assert rel == "runtime/supervisor.py", (rel, text)
    factories = _hits(r"popen_factory[^=]*=\s*subprocess\.Popen", _py_files())
    assert {rel for rel, _l, _t in factories} == {"runtime/supervisor.py"}


def test_no_fake_provider_definitions_or_assignments_in_serving_paths() -> None:
    serving = _py_files(
        "runtime",
        "generation",
        "retrieval",
        "api",
        "providers/llama_cpp.py",
        "providers/embedding.py",
    )
    # serving list currently includes dirs via rglob; llama_cpp.py and
    # embedding.py are files under providers/, handled below.
    serving = [p for p in serving if p.is_file()] + [
        ROOT / "providers" / "llama_cpp.py",
        ROOT / "providers" / "embedding.py",
    ]
    serving = sorted(set(serving))
    assert _hits(r"class\s+\w*[Ff]ake\w*\s*[:(]", serving) == []
    assert _hits(r"FakeProvider|fake_provider|stub_provider", serving) == []
    for rel, lineno, text in _hits(r"fake", serving):
        # Remaining hits must be comment/docstring prose, never code
        # that constructs or selects a fallback.
        assert not re.match(r"(class|def|import|from)\b", text), (rel, lineno, text)
        assert not re.match(r"[A-Za-z_][\w.]*\s*=", text), (rel, lineno, text)
        assert "return" not in text.split()[0], (rel, lineno, text)


def test_chat_completions_only_in_llama_cpp_provider() -> None:
    hits = _hits(r"chat/completions", _py_files())
    assert {rel for rel, _l, _t in hits} == {"providers/llama_cpp.py"}


def test_embedding_loader_pinned_offline() -> None:
    text = (ROOT / "providers" / "embedding.py").read_text(encoding="utf-8")
    assert "local_files_only" in text
    assert "trust_remote_code=False" in text
    assert "SentenceTransformer(" in text  # local-files-only load path


def test_no_remote_generation_env_or_clients() -> None:
    assert _hits(r"OPENAI_API_KEY|api\.openai\.com", _py_files()) == []
    assert _hits(r"^\s*(import|from)\s+openai\b", _py_files()) == []


@pytest.mark.parametrize(
    "rel", ["config.py", "providers/embedding.py", "runtime/profiles.py"]
)
def test_historical_ollama_files_still_only_comments(rel: str) -> None:
    # The three known historical mentions (config docstring note,
    # embedding docstring, profiles docstring) contain no code use.
    text = (ROOT / rel).read_text(encoding="utf-8")
    code_lines = [
        line for line in text.splitlines() if re.search(r"ollama", line, re.IGNORECASE)
    ]
    assert code_lines, rel  # mention still exists; sweep stays honest
    for line in code_lines:
        stripped = line.strip()
        assert not re.match(r"(class|def|import|from)\b", stripped)
        assert not re.match(r"[A-Za-z_][\w.]*\s*=", stripped)

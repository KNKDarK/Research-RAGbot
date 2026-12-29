"""Retrieval evaluation CLI (Phase 5A): reproducible harness runs.

Usage:
    # Synthetic smoke fixture (default; temp storage, fake providers):
    python -m ragbot.evaluate --output artifacts/smoke-report.json

    # Dataset against the real configured database, lexical leg only
    # (dense providers replaced by unavailable fakes; still read-only):
    python -m ragbot.evaluate --mode sqlite --allow-live \\
        --dataset path/to/dataset.json --output artifacts/report.json

    # Dataset against the real configured stack (Ollama + Qdrant),
    # read-only; requires the explicit --allow-live opt-in:
    python -m ragbot.evaluate --mode live --allow-live \\
        --dataset path/to/dataset.json --output artifacts/report.json

    # Run + compare against a previous report:
    python -m ragbot.evaluate --mode live --allow-live \\
        --dataset path/to/dataset.json --output artifacts/report.json \\
        --baseline artifacts/baseline.json \\
        --comparison-output artifacts/comparison.json

    # Compare two existing reports (no retrieval executed):
    python -m ragbot.evaluate compare --baseline old.json \\
        --current new.json --output comparison.json \\
        [--threshold chunk_recall@6=0.05]

Safety: this CLI never calls the generation model, never creates
chats, never writes to Qdrant, and never activates/rebuilds an
index. ``sqlite``/``live`` modes open the configured database only
after an explicit ``--allow-live`` flag and refuse to create a
missing database; retrieval itself performs no writes.

Exit codes: 0 success; 1 operational failure (including "some or
all queries failed" for ``run``, with the report still written
whenever execution happened); 2 usage/argument errors (argparse).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ragbot.config import Settings
from ragbot.evaluation.dataset import (
    DatasetError,
    EvalDataset,
    dataset_content_hash,
    load_dataset,
)
from ragbot.evaluation.runner import (
    METRIC_NAMES,
    EvaluationFailed,
    QueryExecution,
    compare_reports,
    ensure_any_evaluated,
    evaluate_dataset,
    retrieval_config_from_settings,
)
from ragbot.evaluation.smoke import (
    SMOKE_DIMENSION,
    SmokeEmbedder,
    SmokeVectorIndex,
    build_smoke_fixture,
)
from ragbot.providers.ollama import OllamaClient
from ragbot.providers.qdrant import QdrantVectorIndex
from ragbot.providers.reranking import LocalCrossEncoderReranker
from ragbot.retrieval.service import RetrievalError, RetrievalService
from ragbot.storage.catalog import IndexManifestRepository
from ragbot.storage.database import Database

__all__ = ["main"]


def _manifest_summary(manifest: Any) -> dict[str, Any]:
    return {
        "index_version": manifest.index_version,
        "collection_name": manifest.collection_name,
        "embedding_model": manifest.embedding_model,
        "vector_dimension": manifest.vector_dimension,
        "status": manifest.status.value,
        "document_count": manifest.document_count,
        "vector_count": manifest.vector_count,
    }


def _active_index(database: Database) -> dict[str, Any] | None:
    try:
        manifest = IndexManifestRepository(database).get_active()
    except Exception:  # noqa: BLE001 - report records null; queries surface the real error
        return None
    return _manifest_summary(manifest) if manifest is not None else None


def _git_commit() -> str | None:
    """Best-effort app git commit (repo root found by walking up)."""
    for parent in Path(__file__).resolve().parents:
        if (parent / ".git").exists():
            try:
                completed = subprocess.run(
                    ["git", "-C", str(parent), "rev-parse", "HEAD"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                return None
            commit = completed.stdout.strip()
            return commit if completed.returncode == 0 and commit else None
    return None


def _execute_for_service(service: RetrievalService):
    """Adapt a RetrievalService to the runner's execute protocol."""

    def execute(query):  # type: ignore[no-untyped-def]
        try:
            result = service.search(
                query.query, document_ids=query.document_ids, origin=query.origin
            )
        except RetrievalError as exc:
            return QueryExecution(
                result=None, error_code=exc.code, error_detail=str(exc)
            )
        return QueryExecution(result=result)

    return execute


def _write_json(path: str | Path, data: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _load_report(path: str) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"report at {path} is not a JSON object")
    return data


def _parse_thresholds(
    parser: argparse.ArgumentParser, raw: list[str]
) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for item in raw:
        metric, separator, value = item.partition("=")
        if not separator or metric not in METRIC_NAMES:
            parser.error(
                f"invalid --threshold {item!r}; expected METRIC=VALUE with "
                f"METRIC one of: {', '.join(METRIC_NAMES)}"
            )
        try:
            thresholds[metric] = float(value)
        except ValueError:
            parser.error(f"invalid --threshold value in {item!r}")
    return thresholds


def _fail(message: str) -> int:
    print(json.dumps({"error": message}), file=sys.stderr)
    return 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragbot.evaluate",
        description="Reproducible retrieval evaluation harness (Phase 5A).",
    )
    subparsers = parser.add_subparsers(dest="command")

    run = subparsers.add_parser("run", help="execute a dataset and write a report")
    run.add_argument("--dataset", help="dataset JSON (required unless --mode fakes)")
    run.add_argument("--output", required=True, help="report JSON path to write")
    run.add_argument(
        "--mode",
        choices=["fakes", "sqlite", "live"],
        default="fakes",
        help="fakes: synthetic smoke fixture in temp storage (default); "
        "sqlite: configured database, lexical leg only; "
        "live: configured Ollama + Qdrant (read-only)",
    )
    run.add_argument(
        "--allow-live",
        action="store_true",
        help="explicit opt-in required for sqlite/live modes",
    )
    run.add_argument(
        "--rerank",
        action="store_true",
        help="fakes mode only: enable the deterministic fake reranker "
        "for A/B runs (for sqlite/live set RAG_RERANKER_ENABLED=true)",
    )
    run.add_argument("--baseline", help="previous report JSON to compare against")
    run.add_argument(
        "--comparison-output", help="where to write the comparison (with --baseline)"
    )
    run.add_argument(
        "--threshold",
        action="append",
        default=[],
        metavar="METRIC=VALUE",
        help="tolerated drop per metric for baseline comparison (repeatable)",
    )
    run.add_argument(
        "--emit-dataset",
        help="fakes mode: also write the resolved smoke dataset JSON here",
    )

    compare = subparsers.add_parser(
        "compare", help="compare two existing reports without executing retrieval"
    )
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--current", required=True)
    compare.add_argument("--output", required=True)
    compare.add_argument(
        "--threshold",
        action="append",
        default=[],
        metavar="METRIC=VALUE",
        help="tolerated drop per metric (repeatable)",
    )
    return parser


def _run_compare(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    thresholds = _parse_thresholds(parser, args.threshold)
    try:
        baseline = _load_report(args.baseline)
        current = _load_report(args.current)
    except (OSError, TypeError, ValueError) as exc:
        return _fail(f"cannot load report: {exc}")
    comparison = compare_reports(baseline, current, thresholds=thresholds)
    try:
        _write_json(args.output, comparison)
    except OSError as exc:
        return _fail(f"cannot write comparison: {exc}")
    print(f"verdict: {comparison['verdict']}")
    for reason in comparison["incomparability_reasons"]:
        print(f"incomparable: {reason}", file=sys.stderr)
    changes = comparison["per_query_changes"]
    print(
        "per-query changes: "
        f"improved={len(changes['improved_query_ids'])} "
        f"regressed={len(changes['regressed_query_ids'])} "
        f"newly_failed={len(changes['newly_failed_query_ids'])}"
    )
    print(f"comparison written to {args.output}")
    return 0


@dataclass
class _ResolvedExecution:
    dataset: EvalDataset
    service: RetrievalService
    settings: Settings
    dataset_hash: str
    embedding: dict[str, Any]
    environment: dict[str, Any]
    active_index: dict[str, Any] | None


def _resolve_execution(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> _ResolvedExecution | int:
    """Build (dataset, service, settings, hash, embedding, env, active_index).

    Returns an exit code instead when setup fails before execution.
    """
    if args.mode == "fakes":
        if args.dataset:
            parser.error(
                "--dataset cannot be used with --mode fakes: the smoke "
                "fixture provides its own dataset (use --mode sqlite/live "
                "for a file dataset, or --emit-dataset to inspect it)"
            )
        fixture_root = Path(tempfile.mkdtemp(prefix="ragbot-eval-smoke-"))
        fixture = build_smoke_fixture(fixture_root, rerank=args.rerank)
        if args.emit_dataset:
            _write_json(args.emit_dataset, fixture.dataset_dict)
        settings = fixture.settings
        return _ResolvedExecution(
            dataset=fixture.dataset,
            service=fixture.service,
            settings=settings,
            dataset_hash=fixture.content_hash,
            embedding={
                "provider": "smoke-fake-embedder",
                "model": settings.embed_model,
                "dimension": SMOKE_DIMENSION,
            },
            environment={
                "mode": "fakes",
                "ollama": "not_applicable",
                "qdrant": "not_applicable",
            },
            active_index=_active_index(fixture.database),
        )

    if not args.allow_live:
        parser.error(
            f"--mode {args.mode} reads the configured production database; "
            "pass --allow-live to opt in explicitly"
        )
    if not args.dataset:
        parser.error("--dataset is required unless --mode fakes")

    try:
        dataset = load_dataset(args.dataset)
    except DatasetError as exc:
        return _fail(f"invalid dataset: {exc}")

    settings = Settings.from_env()
    database_path = settings.resolved_database_path
    if not database_path.exists():
        return _fail(
            "configured database does not exist; refusing to create one "
            "for a read-only evaluation run"
        )
    database = Database(database_path)
    database.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )

    if args.mode == "sqlite":
        embedder: Any = SmokeEmbedder(model=settings.embed_model, available=False)
        vector_index: Any = SmokeVectorIndex(available=False)
        embedding: dict[str, Any] = {
            "provider": "smoke-fake-unavailable",
            "model": None,
            "dimension": None,
        }
        environment = {
            "mode": "sqlite",
            "ollama": "not_applicable",
            "qdrant": "not_applicable",
        }
    else:  # live
        embedder = OllamaClient(settings, timeout=settings.embedding_timeout_seconds)
        vector_index = QdrantVectorIndex(
            settings, timeout=settings.qdrant_timeout_seconds
        )
        embedding = {
            "provider": "ollama",
            "model": settings.embed_model,
            "dimension": None,
        }
        environment = {"mode": "live"}
        for label, client in (("ollama", embedder), ("qdrant", vector_index)):
            try:
                environment[label] = (
                    "verified" if client.is_available() else "unavailable"
                )
            except Exception:  # noqa: BLE001 - recorded, per-query errors carry detail
                environment[label] = "error"

    active_index = _active_index(database)
    if active_index is not None and embedding.get("dimension") is None:
        embedding["dimension"] = active_index.get("vector_dimension")

    reranker = (
        LocalCrossEncoderReranker(
            settings.reranker_model,
            model_path=settings.reranker_model_path,
            batch_size=settings.rerank_batch_size,
            concurrency=settings.rerank_concurrency,
        )
        if settings.reranker_enabled
        else None
    )
    service = RetrievalService(
        database, settings, embedder, vector_index, reranker=reranker
    )
    return _ResolvedExecution(
        dataset=dataset,
        service=service,
        settings=settings,
        dataset_hash=dataset_content_hash(args.dataset),
        embedding=embedding,
        environment=environment,
        active_index=active_index,
    )


def _run_evaluate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.rerank and args.mode != "fakes":
        parser.error(
            "--rerank is only valid with --mode fakes; for sqlite/live "
            "set RAG_RERANKER_ENABLED=true in the environment"
        )
    thresholds = _parse_thresholds(parser, args.threshold)
    if args.baseline and not args.comparison_output:
        parser.error("--comparison-output is required with --baseline")
    baseline_report: dict[str, Any] | None = None
    if args.baseline:
        try:
            baseline_report = _load_report(args.baseline)
        except (OSError, TypeError, ValueError) as exc:
            return _fail(f"cannot load baseline report: {exc}")

    resolved = _resolve_execution(args, parser)
    if isinstance(resolved, int):
        return resolved
    dataset = resolved.dataset
    service = resolved.service
    settings = resolved.settings
    data_hash = resolved.dataset_hash
    embedding = resolved.embedding
    environment = resolved.environment
    active_index = resolved.active_index

    report = evaluate_dataset(
        dataset,
        execute=_execute_for_service(service),
        dataset_hash=data_hash,
        config=retrieval_config_from_settings(settings),
        mode=args.mode,
        embedding=embedding,
        active_index=active_index,
        environment_verification=environment,
        app_git_commit=_git_commit(),
        scrub_paths=[str(settings.app_data_dir), str(Path.cwd())],
    )
    try:
        _write_json(args.output, report)
    except OSError as exc:
        return _fail(f"cannot write report: {exc}")

    summary = report["summary"]
    print(
        f"mode={args.mode} dataset={dataset.metadata.name}"
        f"@{dataset.metadata.revision} queries={summary['query_count']} "
        f"evaluated={summary['evaluated_query_count']} "
        f"failed={summary['failed_query_count']} "
        f"chunk_recall@6={summary['chunk_recall@6']:.3f} "
        f"chunk_mrr@6={summary['chunk_mrr@6']:.3f}"
    )
    print(f"report written to {args.output}")

    exit_code = 0
    try:
        ensure_any_evaluated(report)
    except EvaluationFailed as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        exit_code = 1
    if summary["failed_query_count"]:
        print(
            f"warning: {summary['failed_query_count']} quer(ies) failed; "
            "see the report errors list (failures are excluded from "
            "metric denominators, not scored as zero retrieval)",
            file=sys.stderr,
        )
        exit_code = 1

    if baseline_report is not None:
        comparison = compare_reports(baseline_report, report, thresholds=thresholds)
        try:
            _write_json(args.comparison_output, comparison)
        except OSError as exc:
            return _fail(f"cannot write comparison: {exc}")
        print(f"comparison verdict: {comparison['verdict']}")
        for reason in comparison["incomparability_reasons"]:
            print(f"incomparable: {reason}", file=sys.stderr)
        print(f"comparison written to {args.comparison_output}")

    return exit_code


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0].startswith("-"):
        args_list = ["run", *args_list]
    parser = _build_parser()
    args = parser.parse_args(args_list)
    if args.command == "compare":
        return _run_compare(args, parser)
    if args.command == "run":
        return _run_evaluate(args, parser)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Reproducible retrieval evaluation harness (Phase 5A).

Versioned datasets, deterministic metrics, JSON reports, and
baseline comparison for the Phase 4A hybrid retrieval pipeline.
Evaluation is read-only against production state in live mode and
uses disposable synthetic fixtures by default; it never calls the
generation model, creates chats, or writes to Qdrant/SQLite.
"""

from ragbot.evaluation.dataset import (
    SUPPORTED_FORMAT_VERSIONS,
    DatasetError,
    EvalDataset,
    EvalQuery,
    load_dataset,
    parse_dataset,
)
from ragbot.evaluation.metrics import REPORT_KS, aggregate_outcomes
from ragbot.evaluation.runner import (
    EvaluationFailed,
    compare_reports,
    evaluate_dataset,
)

__all__ = [
    "REPORT_KS",
    "SUPPORTED_FORMAT_VERSIONS",
    "DatasetError",
    "EvalDataset",
    "EvalQuery",
    "EvaluationFailed",
    "aggregate_outcomes",
    "compare_reports",
    "evaluate_dataset",
    "load_dataset",
    "parse_dataset",
]

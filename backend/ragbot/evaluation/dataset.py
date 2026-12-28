"""Versioned evaluation dataset format (Phase 5A).

A dataset is a single JSON object::

    {
      "format_version": 1,
      "name": "smoke-suite",
      "revision": "1",
      "description": "Deterministic synthetic smoke fixture...",
      "corpus": "smoke-fixture-v1",
      "methodology": "Hand-labelled against the synthetic fixture corpus.",
      "synthetic": true,
      "queries": [
        {
          "query_id": "q-lexical-zephyr",
          "query": "zephyrquill",
          "relevant_chunk_ids": ["smoke-chunk-turbine-1"],
          "acceptable_chunk_ids": ["smoke-chunk-turbine-2"],
          "relevant_document_ids": [],
          "document_ids": null,
          "origin": null,
          "notes": "Lexical-distinctive term.",
          "category": "lexical",
          "tags": ["smoke"],
          "labelled": true
        }
      ]
    }

Relevance semantics (chunk vs document are kept strictly separate):

* ``relevant_chunk_ids`` — exact gold child chunks. A parent-section
  expansion counts only when the gold child chunk itself is in the
  final evidence (its ``chunk_id`` is what evidence carries).
* ``acceptable_chunk_ids`` — explicit substitute chunks that fully
  satisfy the query; they join the chunk-level relevant set for
  hit/recall/MRR, with found-gold vs found-acceptable reported
  separately per query. They must not overlap ``relevant_chunk_ids``.
* ``relevant_document_ids`` — gold documents for document-level
  metrics only; a document match never counts as a chunk match.
* ``document_ids`` — preserved retrieval scope (null = all ready
  documents). Empty list is malformed here too, never "all".
* ``labelled: false`` marks an explicitly **unlabelled diagnostic**
  query (no gold required): it is executed and reported separately
  and excluded from every aggregate denominator.

Validation is strict: unknown fields (top-level and per-query),
duplicate query ids, duplicate gold ids (within or across the
relevant/acceptable chunk lists, and within scope), empty queries,
malformed scopes/origins, and unsupported format versions are all
rejected with :class:`DatasetError`. Identifiers are non-empty
strings, matching the domain's id rules.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ragbot.documents import DocumentOrigin

__all__ = [
    "SUPPORTED_FORMAT_VERSIONS",
    "DatasetError",
    "DatasetMetadata",
    "EvalDataset",
    "EvalQuery",
    "load_dataset",
    "parse_dataset",
]

SUPPORTED_FORMAT_VERSIONS = (1,)

_TOP_LEVEL_FIELDS = {
    "format_version",
    "name",
    "revision",
    "description",
    "corpus",
    "methodology",
    "synthetic",
    "queries",
}
_QUERY_FIELDS = {
    "query_id",
    "query",
    "relevant_chunk_ids",
    "relevant_document_ids",
    "acceptable_chunk_ids",
    "document_ids",
    "origin",
    "notes",
    "category",
    "tags",
    "labelled",
}


class DatasetError(ValueError):
    """Raised when an evaluation dataset is malformed or unsupported."""


@dataclass(frozen=True)
class DatasetMetadata:
    format_version: int
    name: str
    revision: str
    description: str
    corpus: str
    methodology: str
    synthetic: bool


@dataclass(frozen=True)
class EvalQuery:
    query_id: str
    query: str
    relevant_chunk_ids: tuple[str, ...]
    relevant_document_ids: tuple[str, ...]
    acceptable_chunk_ids: tuple[str, ...]
    document_ids: tuple[str, ...] | None
    origin: str | None
    notes: str | None
    category: str | None
    tags: tuple[str, ...]
    labelled: bool


@dataclass(frozen=True)
class EvalDataset:
    metadata: DatasetMetadata
    queries: tuple[EvalQuery, ...]


def _require_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{where} must be a non-empty string")
    return value


def _optional_str(value: Any, where: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise DatasetError(f"{where} must be a string or null")
    return value


def _id_list(value: Any, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise DatasetError(f"{where} must be a list of identifier strings")
    seen: set[str] = set()
    result: list[str] = []
    for item in value:
        _require_str(item, f"{where} entry")
        if item in seen:
            raise DatasetError(f"{where} contains duplicate id {item!r}")
        seen.add(item)
        result.append(item)
    return tuple(result)


def _parse_query(raw: Any, index: int) -> EvalQuery:
    where = f"queries[{index}]"
    if not isinstance(raw, Mapping):
        raise DatasetError(f"{where} must be an object")
    unknown = set(raw) - _QUERY_FIELDS
    if unknown:
        raise DatasetError(
            f"{where} has unknown field(s): {', '.join(sorted(unknown))}"
        )
    for required in ("query_id", "query"):
        if required not in raw:
            raise DatasetError(f"{where} is missing required field {required!r}")
    query_id = _require_str(raw["query_id"], f"{where}.query_id")
    where = f"queries[{index}] ({query_id})"
    query = _require_str(raw["query"], f"{where}.query")

    relevant_chunks = _id_list(
        raw.get("relevant_chunk_ids"), f"{where}.relevant_chunk_ids"
    )
    document_gold = _id_list(
        raw.get("relevant_document_ids"), f"{where}.relevant_document_ids"
    )
    acceptable = _id_list(
        raw.get("acceptable_chunk_ids"), f"{where}.acceptable_chunk_ids"
    )
    overlap = set(relevant_chunks) & set(acceptable)
    if overlap:
        raise DatasetError(
            f"{where}.acceptable_chunk_ids overlaps relevant_chunk_ids: "
            f"{', '.join(sorted(overlap))}"
        )

    scope_raw = raw.get("document_ids")
    if scope_raw is None:
        scope: tuple[str, ...] | None = None
    else:
        if isinstance(scope_raw, list) and len(scope_raw) == 0:
            raise DatasetError(
                f"{where}.document_ids must be non-empty when provided "
                "(omit it for all documents; empty never means all)"
            )
        scope = _id_list(scope_raw, f"{where}.document_ids")

    origin_raw = raw.get("origin")
    origin: str | None = None
    if origin_raw is not None:
        _require_str(origin_raw, f"{where}.origin")
        try:
            origin = DocumentOrigin(origin_raw).value
        except ValueError:
            allowed = ", ".join(sorted(o.value for o in DocumentOrigin))
            raise DatasetError(
                f"{where}.origin must be one of: {allowed}; got {origin_raw!r}"
            ) from None

    labelled_raw = raw.get("labelled", True)
    if not isinstance(labelled_raw, bool):
        raise DatasetError(f"{where}.labelled must be a boolean")
    if labelled_raw and not relevant_chunks and not document_gold:
        raise DatasetError(
            f"{where} is labelled but has no gold labels; provide "
            "relevant_chunk_ids and/or relevant_document_ids, or set "
            '"labelled": false for an explicitly unlabelled diagnostic query'
        )

    tags_raw = raw.get("tags") or []
    if not isinstance(tags_raw, list) or any(
        not isinstance(tag, str) for tag in tags_raw
    ):
        raise DatasetError(f"{where}.tags must be a list of strings")
    tags = tuple(dict.fromkeys(tags_raw))

    return EvalQuery(
        query_id=query_id,
        query=query,
        relevant_chunk_ids=relevant_chunks,
        relevant_document_ids=document_gold,
        acceptable_chunk_ids=acceptable,
        document_ids=scope,
        origin=origin,
        notes=_optional_str(raw.get("notes"), f"{where}.notes"),
        category=_optional_str(raw.get("category"), f"{where}.category"),
        tags=tags,
        labelled=labelled_raw,
    )


def parse_dataset(data: Any) -> EvalDataset:
    """Validate parsed JSON data into an :class:`EvalDataset`."""
    if not isinstance(data, Mapping):
        raise DatasetError("dataset root must be a JSON object")
    unknown = set(data) - _TOP_LEVEL_FIELDS
    if unknown:
        raise DatasetError(
            f"dataset has unknown field(s): {', '.join(sorted(unknown))}"
        )
    version = data.get("format_version")
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version not in SUPPORTED_FORMAT_VERSIONS
    ):
        raise DatasetError(
            f"unsupported format_version {version!r}; supported: "
            f"{', '.join(str(v) for v in SUPPORTED_FORMAT_VERSIONS)}"
        )
    for required in ("name", "revision", "corpus", "queries"):
        if required not in data:
            raise DatasetError(f"dataset is missing required field {required!r}")
    synthetic = data.get("synthetic", False)
    if not isinstance(synthetic, bool):
        raise DatasetError("synthetic must be a boolean")
    queries_raw = data["queries"]
    if not isinstance(queries_raw, list) or not queries_raw:
        raise DatasetError("queries must be a non-empty list")
    queries: list[EvalQuery] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(queries_raw):
        query = _parse_query(raw, index)
        if query.query_id in seen_ids:
            raise DatasetError(f"duplicate query_id {query.query_id!r}")
        seen_ids.add(query.query_id)
        queries.append(query)
    return EvalDataset(
        metadata=DatasetMetadata(
            format_version=version,
            name=_require_str(data["name"], "name"),
            revision=_require_str(data["revision"], "revision"),
            description=_optional_str(data.get("description"), "description") or "",
            corpus=_require_str(data["corpus"], "corpus"),
            methodology=_optional_str(data.get("methodology"), "methodology") or "",
            synthetic=synthetic,
        ),
        queries=tuple(queries),
    )


def load_dataset(path: str | Path) -> EvalDataset:
    """Load and validate a dataset JSON file."""
    try:
        raw_text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"cannot read dataset file: {exc}") from exc
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise DatasetError(f"dataset file is not valid JSON: {exc}") from exc
    return parse_dataset(data)


def dataset_content_hash(path: str | Path) -> str:
    """SHA-256 of the dataset file bytes (identity for comparisons)."""
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def query_scope_tuple(document_ids: Sequence[str] | None) -> tuple[str, ...] | None:
    """Canonical scope form used in reports (None = all documents)."""
    return tuple(document_ids) if document_ids is not None else None

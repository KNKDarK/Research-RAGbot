"""Evaluation dataset loading/validation tests (Phase 5A)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from ragbot.evaluation.dataset import (
    SUPPORTED_FORMAT_VERSIONS,
    DatasetError,
    load_dataset,
    parse_dataset,
)


def _query(**overrides: Any) -> dict[str, Any]:
    query: dict[str, Any] = {
        "query_id": "q1",
        "query": "alpha beta",
        "relevant_chunk_ids": ["chunk-1"],
        "relevant_document_ids": ["doc-1"],
    }
    query.update(overrides)
    return query


def _dataset(**overrides: Any) -> dict[str, Any]:
    dataset: dict[str, Any] = {
        "format_version": 1,
        "name": "test-suite",
        "revision": "1",
        "description": "Unit-test dataset.",
        "corpus": "corpus-1",
        "methodology": "Hand-labelled for tests.",
        "synthetic": False,
        "queries": [_query()],
    }
    dataset.update(overrides)
    return dataset


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_valid_dataset_parses_with_metadata_and_defaults() -> None:
    parsed = parse_dataset(_dataset())
    assert parsed.metadata.format_version == 1
    assert parsed.metadata.name == "test-suite"
    assert parsed.metadata.revision == "1"
    assert parsed.metadata.corpus == "corpus-1"
    assert parsed.metadata.synthetic is False
    assert len(parsed.queries) == 1
    query = parsed.queries[0]
    assert query.query_id == "q1"
    assert query.query == "alpha beta"
    assert query.relevant_chunk_ids == ("chunk-1",)
    assert query.relevant_document_ids == ("doc-1",)
    assert query.acceptable_chunk_ids == ()
    assert query.document_ids is None
    assert query.origin is None
    assert query.labelled is True
    assert query.tags == ()


def test_scope_and_origin_preserved_exactly() -> None:
    parsed = parse_dataset(
        _dataset(
            queries=[
                _query(
                    document_ids=["doc-9", "doc-7"],
                    origin="uploaded",
                    acceptable_chunk_ids=["chunk-2"],
                    tags=["a", "b", "a"],
                    category="scoped",
                    notes="keep me",
                )
            ]
        )
    )
    query = parsed.queries[0]
    assert query.document_ids == ("doc-9", "doc-7")
    assert query.origin == "uploaded"
    assert query.acceptable_chunk_ids == ("chunk-2",)
    assert query.tags == ("a", "b")  # de-duplicated, order preserved
    assert query.category == "scoped"
    assert query.notes == "keep me"


def test_unlabelled_diagnostic_query_without_gold_is_allowed() -> None:
    parsed = parse_dataset(
        _dataset(
            queries=[
                _query(
                    relevant_chunk_ids=[],
                    relevant_document_ids=[],
                    labelled=False,
                )
            ]
        )
    )
    assert parsed.queries[0].labelled is False


def test_load_dataset_from_file_and_content(tmp_path) -> None:
    path = tmp_path / "d.json"
    path.write_text(json.dumps(_dataset()), encoding="utf-8")
    parsed = load_dataset(path)
    assert parsed.metadata.name == "test-suite"


# ---------------------------------------------------------------------------
# Version / structure rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("version", [2, 0, -1, "1", 1.0, True, None])
def test_unsupported_format_version_rejected(version: Any) -> None:
    data = _dataset()
    if version is None:
        data.pop("format_version")
    else:
        data["format_version"] = version
    with pytest.raises(DatasetError, match="unsupported format_version"):
        parse_dataset(data)


def test_supported_versions_constant() -> None:
    assert SUPPORTED_FORMAT_VERSIONS == (1,)


def test_unknown_top_level_field_rejected() -> None:
    with pytest.raises(DatasetError, match="unknown field"):
        parse_dataset(_dataset(surprise=True))


def test_unknown_query_field_rejected() -> None:
    with pytest.raises(DatasetError, match="unknown field"):
        parse_dataset(_dataset(queries=[_query(bogus_field=1)]))


@pytest.mark.parametrize("field", ["name", "revision", "corpus", "queries"])
def test_missing_required_top_level_field_rejected(field: str) -> None:
    data = _dataset()
    data.pop(field)
    with pytest.raises(DatasetError, match="missing required field"):
        parse_dataset(data)


def test_empty_queries_list_rejected() -> None:
    with pytest.raises(DatasetError, match="non-empty list"):
        parse_dataset(_dataset(queries=[]))


def test_non_object_root_rejected() -> None:
    with pytest.raises(DatasetError, match="JSON object"):
        parse_dataset([1, 2, 3])


def test_non_object_query_rejected() -> None:
    with pytest.raises(DatasetError, match="must be an object"):
        parse_dataset(_dataset(queries=["nope"]))


def test_empty_name_rejected() -> None:
    with pytest.raises(DatasetError, match="name must be a non-empty string"):
        parse_dataset(_dataset(name="  "))


def test_non_bool_synthetic_rejected() -> None:
    with pytest.raises(DatasetError, match="synthetic must be a boolean"):
        parse_dataset(_dataset(synthetic="yes"))


# ---------------------------------------------------------------------------
# Per-query validation
# ---------------------------------------------------------------------------


def test_duplicate_query_id_rejected() -> None:
    with pytest.raises(DatasetError, match="duplicate query_id"):
        parse_dataset(_dataset(queries=[_query(), _query(query="other")]))


@pytest.mark.parametrize("bad", ["", "   ", None, 42])
def test_empty_or_missing_query_or_id_rejected(bad: Any) -> None:
    if bad is None:
        query = _query()
        query.pop("query")
        with pytest.raises(DatasetError, match="missing required field"):
            parse_dataset(_dataset(queries=[query]))
        return
    with pytest.raises(DatasetError):
        parse_dataset(_dataset(queries=[_query(query=bad)]))
    with pytest.raises(DatasetError):
        parse_dataset(_dataset(queries=[_query(query_id=bad)]))


@pytest.mark.parametrize(
    "field",
    [
        "relevant_chunk_ids",
        "relevant_document_ids",
        "acceptable_chunk_ids",
        "document_ids",
    ],
)
def test_duplicate_ids_within_a_list_rejected(field: str) -> None:
    query = _query(**{field: ["x-1", "x-1"]})
    if field == "document_ids":
        query["document_ids"] = ["doc-1", "doc-1"]
    with pytest.raises(DatasetError, match="duplicate id"):
        parse_dataset(_dataset(queries=[query]))


def test_acceptable_overlapping_relevant_rejected() -> None:
    with pytest.raises(DatasetError, match="overlaps relevant_chunk_ids"):
        parse_dataset(_dataset(queries=[_query(acceptable_chunk_ids=["chunk-1"])]))


def test_labelled_without_any_gold_rejected() -> None:
    with pytest.raises(DatasetError, match="labelled but has no gold"):
        parse_dataset(
            _dataset(queries=[_query(relevant_chunk_ids=[], relevant_document_ids=[])])
        )


def test_labelled_document_gold_only_is_allowed() -> None:
    parsed = parse_dataset(_dataset(queries=[_query(relevant_chunk_ids=[])]))
    assert parsed.queries[0].relevant_chunk_ids == ()
    assert parsed.queries[0].relevant_document_ids == ("doc-1",)


def test_empty_document_ids_scope_rejected_never_means_all() -> None:
    with pytest.raises(DatasetError, match="empty never means all"):
        parse_dataset(_dataset(queries=[_query(document_ids=[])]))


def test_invalid_origin_rejected_with_allowed_values() -> None:
    with pytest.raises(DatasetError, match="origin must be one of"):
        parse_dataset(_dataset(queries=[_query(origin="web-scrape")]))


def test_non_string_id_entry_rejected() -> None:
    with pytest.raises(DatasetError, match="non-empty string"):
        parse_dataset(_dataset(queries=[_query(relevant_chunk_ids=[123])]))


def test_non_list_gold_rejected() -> None:
    with pytest.raises(DatasetError, match="must be a list"):
        parse_dataset(_dataset(queries=[_query(relevant_chunk_ids="chunk-1")]))


def test_non_bool_labelled_rejected() -> None:
    with pytest.raises(DatasetError, match="labelled must be a boolean"):
        parse_dataset(_dataset(queries=[_query(labelled="no")]))


def test_non_string_tags_rejected() -> None:
    with pytest.raises(DatasetError, match="tags must be a list of strings"):
        parse_dataset(_dataset(queries=[_query(tags=["ok", 7])]))


# ---------------------------------------------------------------------------
# File-level failures
# ---------------------------------------------------------------------------


def test_load_missing_file_is_dataset_error(tmp_path) -> None:
    with pytest.raises(DatasetError, match="cannot read dataset file"):
        load_dataset(tmp_path / "missing.json")


def test_load_invalid_json_is_dataset_error(tmp_path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(DatasetError, match="not valid JSON"):
        load_dataset(path)

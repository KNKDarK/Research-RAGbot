"""Qdrant provider tests: request shapes, parsing, error taxonomy.

Fake transport only — no Qdrant server required.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest

from ragbot.config import Settings
from ragbot.providers.qdrant import (
    QdrantError,
    QdrantUnavailable,
    QdrantVectorIndex,
    VectorPoint,
)

Responder = Callable[[str, str, object], tuple[int, dict[str, object]]]


class RecordingTransport:
    def __init__(self, responder: Responder) -> None:
        self.responder = responder
        self.requests: list[tuple[str, str, object]] = []

    def __call__(
        self,
        method: str,
        url: str,
        payload: dict[str, object] | list[dict[str, object]] | None,
        timeout: float,
    ) -> tuple[int, dict[str, object]]:
        self.requests.append((method, url, payload))
        return self.responder(method, url, payload)


def _client(responder: Responder) -> tuple[QdrantVectorIndex, RecordingTransport]:
    transport = RecordingTransport(responder)
    return QdrantVectorIndex(Settings.from_env({}), transport=transport), transport


def _ok(method: str, url: str, payload: object) -> tuple[int, dict[str, object]]:
    return 200, {"result": {"status": "ok"}}


def test_is_available_probes_readyz() -> None:
    client, transport = _client(lambda m, u, p: (200, {}))
    assert client.is_available() is True
    assert transport.requests[0][1].endswith("/readyz")

    down, _t = _client(lambda m, u, p: (503, {}))
    assert down.is_available() is False

    def refused(method: str, url: str, payload: object):
        raise QdrantUnavailable("connection refused")

    unreachable, _t2 = _client(refused)
    assert unreachable.is_available() is False


def test_create_collection_shape_and_validation() -> None:
    client, transport = _client(_ok)
    client.create_collection("ragbot-idx-x", dimension=1024)
    method, url, payload = transport.requests[-1]
    assert method == "PUT"
    assert url.endswith("/collections/ragbot-idx-x")
    assert payload == {"vectors": {"size": 1024, "distance": "Cosine"}}
    with pytest.raises(ValueError, match="dimension"):
        client.create_collection("c", dimension=0)
    with pytest.raises(ValueError, match="distance"):
        client.create_collection("c", dimension=4, distance="manhattan")


def test_create_collection_conflict_surfaces_status() -> None:
    client, _t = _client(lambda m, u, p: (409, {"error": "already exists"}))
    with pytest.raises(QdrantError, match="already exists") as excinfo:
        client.create_collection("c", dimension=4)
    assert excinfo.value.status == 409


def test_collection_info_parsing_present_and_missing() -> None:
    def responder(method: str, url: str, payload: object):
        if url.endswith("/collections/missing"):
            return 404, {"error": "not found"}
        return 200, {
            "result": {
                "points_count": 7,
                "config": {"params": {"vectors": {"size": 4, "distance": "Cosine"}}},
                "payload_schema": {"document_id": {}, "page_start": {}},
            }
        }

    client, _t = _client(responder)
    info = client.collection_info("present")
    assert info is not None
    assert info.points_count == 7
    assert info.vector_dimension == 4
    assert info.distance == "cosine"
    assert info.payload_indexed_fields == ("document_id", "page_start")
    assert client.collection_info("missing") is None


def test_payload_indexes_use_put_index_endpoint() -> None:
    client, transport = _client(_ok)
    client.ensure_payload_indexes(
        "c", {"document_id": "keyword", "page_start": "integer"}
    )
    assert [url for _m, url, _p in transport.requests] == [
        "http://127.0.0.1:6333/collections/c/index"
    ] * 2
    payloads = [payload for _m, _u, payload in transport.requests]
    assert payloads == [
        {"field_name": "document_id", "field_schema": {"type": "keyword"}},
        {"field_name": "page_start", "field_schema": {"type": "integer"}},
    ]
    with pytest.raises(ValueError, match="unsupported"):
        client.ensure_payload_indexes("c", {"x": "geo"})


def test_upsert_shape_wait_and_validation() -> None:
    client, transport = _client(_ok)
    client.upsert_points(
        "c", [VectorPoint(id="p1", vector=(0.1, 0.2), payload={"document_id": "d1"})]
    )
    method, url, payload = transport.requests[-1]
    assert method == "PUT"
    assert url.endswith("/collections/c/points?wait=true")
    assert payload == {
        "points": [{"id": "p1", "vector": [0.1, 0.2], "payload": {"document_id": "d1"}}]
    }
    with pytest.raises(ValueError, match="at least one"):
        client.upsert_points("c", [])
    with pytest.raises(ValueError, match="finite"):
        client.upsert_points("c", [VectorPoint(id="p", vector=(math.nan,))])


def test_count_points_filters_and_parsing() -> None:
    def responder(method: str, url: str, payload: object):
        return 200, {"result": {"count": 3}}

    client, transport = _client(responder)
    assert client.count_points("c", document_id="d1", index_version="idx-1") == 3
    _m, _u, payload = transport.requests[-1]
    assert payload == {
        "exact": True,
        "filter": {
            "must": [
                {"key": "document_id", "match": {"value": "d1"}},
                {"key": "index_version", "match": {"value": "idx-1"}},
            ]
        },
    }
    assert client.count_points("c") == 3
    _m, _u, payload2 = transport.requests[-1]
    assert payload2 == {"exact": True}


def test_alias_listing_and_atomic_set() -> None:
    def responder(method: str, url: str, payload: object):
        if method == "GET":
            return 200, {
                "result": {
                    "collection_aliases": [
                        {"collection_name": "old", "alias_name": "ragbot_chunks"}
                    ]
                }
            }
        return 200, {"result": {"status": "ok"}}

    client, transport = _client(responder)
    assert client.alias_target("ragbot_chunks") == "old"
    assert client.alias_target("nope") is None
    client.set_alias("ragbot_chunks", "new")
    method, url, payload = transport.requests[-1]
    assert method == "PUT" and url.endswith("/collections/aliases")
    # Atomic switch: delete + create in one action list.
    assert payload == [
        {"delete_alias": {"alias_name": "ragbot_chunks"}},
        {
            "create_alias": {
                "collection_name": "new",
                "alias_name": "ragbot_chunks",
            }
        },
    ]


def test_alias_set_without_existing_alias_sends_create_only() -> None:
    def responder(method: str, url: str, payload: object):
        if method == "GET":
            return 200, {"result": {"collection_aliases": []}}
        return 200, {"result": {"status": "ok"}}

    client, transport = _client(responder)
    client.set_alias("ragbot_chunks", "new")
    _m, _u, payload = transport.requests[-1]
    assert payload == [
        {
            "create_alias": {
                "collection_name": "new",
                "alias_name": "ragbot_chunks",
            }
        }
    ]


def test_server_error_carries_status() -> None:
    client, _t = _client(lambda m, u, p: (500, {"error": "internal"}))
    with pytest.raises(QdrantError, match="internal") as excinfo:
        client.list_collections()
    assert excinfo.value.status == 500

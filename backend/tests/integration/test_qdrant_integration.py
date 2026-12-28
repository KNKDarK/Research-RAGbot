"""Live-Qdrant integration tests (marker: ``integration``).

Run explicitly (``pytest -m integration``) on a machine with a Qdrant
server already running (see docker-compose.qdrant.yml). The test
creates *only* resources named with its own random suffix and deletes
exactly those in cleanup — it never touches existing collections.

Skipped automatically when Qdrant is unreachable, so default test
runs (and CI sandboxes without a server) stay green. A skip here is
NOT verification: only a passing run against a real server counts.
"""

from __future__ import annotations

import contextlib
import uuid

import pytest

from ragbot.config import Settings
from ragbot.providers.qdrant import QdrantVectorIndex, VectorPoint

pytestmark = pytest.mark.integration


def test_qdrant_roundtrip_on_isolated_temporary_collection() -> None:
    settings = Settings.from_env()
    client = QdrantVectorIndex(settings, timeout=5.0)
    if not client.is_available():
        pytest.skip("local Qdrant server is not reachable")
    suffix = uuid.uuid4().hex[:8]
    collection = f"ragbot_test_{suffix}"
    alias = f"ragbot_test_alias_{suffix}"
    try:
        client.create_collection(collection, dimension=4, distance="cosine")
        client.ensure_payload_indexes(
            collection, {"document_id": "keyword", "index_version": "keyword"}
        )
        client.upsert_points(
            collection,
            [
                VectorPoint(
                    id=str(uuid.uuid4()),
                    vector=(0.1, 0.2, 0.3, 0.4),
                    payload={"document_id": "doc-1", "index_version": "idx-test"},
                ),
                VectorPoint(
                    id=str(uuid.uuid4()),
                    vector=(0.4, 0.3, 0.2, 0.1),
                    payload={"document_id": "doc-2", "index_version": "idx-test"},
                ),
            ],
        )
        assert client.count_points(collection) == 2
        assert client.count_points(collection, document_id="doc-1") == 1
        assert (
            client.count_points(
                collection, document_id="doc-1", index_version="idx-other"
            )
            == 0
        )
        info = client.collection_info(collection)
        assert info is not None
        assert info.vector_dimension == 4
        assert info.distance == "cosine"
        client.set_alias(alias, collection)
        assert client.alias_target(alias) == collection
    finally:
        # Clean up ONLY what this test created (best effort).
        with contextlib.suppress(Exception):
            if alias in client.list_aliases():
                client._call(  # test-only cleanup via alias endpoint
                    "PUT",
                    "/collections/aliases",
                    [{"delete_alias": {"alias_name": alias}}],  # type: ignore[arg-type]
                )
        with contextlib.suppress(Exception):
            client.delete_collection(collection)

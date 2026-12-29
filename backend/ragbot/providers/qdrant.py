"""Qdrant server-mode vector index access (Phase 3).

Implemented on the standard-library HTTP client like the other
first-party providers: no SDK dependency, and tests inject a fake ``Transport`` so
no Qdrant server or network is needed. This talks to a Qdrant
*server* configured by ``RAG_QDRANT_URL`` (loopback by default);
Qdrant local/embedded mode is deliberately **not** supported.

Only filterable metadata lives in point payloads (chunk/document/
parent ids, origin, page range, embedding model, index version,
collection) — never chunk text, parent text, or document contents.
Point IDs are supplied by the indexing layer (deterministic), so
retries upsert the same points instead of duplicating them.

Collection safety rules enforced by callers (the indexing service),
documented here because the provider is deliberately dumb: versioned
collections are created with the discovered vector dimension and an
explicit distance, payload indexes are created for the filter fields,
and deletions are never issued by application code paths (the single
``delete_collection`` exists for cleaning up resources a test created
itself).
"""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ragbot.config import Settings

__all__ = [
    "CollectionInfo",
    "QdrantError",
    "QdrantUnavailable",
    "QdrantVectorIndex",
    "ScoredPoint",
    "Transport",
    "VectorIndexProvider",
    "VectorPoint",
]

# (method, url, json payload or None, timeout seconds) -> (HTTP status, body)
# Payloads are JSON objects, except the alias endpoint which takes a
# bare list of action objects applied atomically by Qdrant.
Transport = Callable[
    [str, str, "dict[str, object] | list[dict[str, object]] | None", float],
    tuple[int, dict[str, object]],
]

_DISTANCES = {"cosine": "Cosine", "euclid": "Euclid", "dot": "Dot"}
_PAYLOAD_INDEX_TYPES = {"keyword", "integer", "float", "bool", "datetime", "text"}


class QdrantError(RuntimeError):
    """Qdrant returned an error status or a malformed response.

    ``status`` carries the HTTP status when the server responded (used
    to distinguish transient 5xx from permanent 4xx failures).
    """

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class QdrantUnavailable(QdrantError):
    """Qdrant could not be reached at all (refused, timeout, DNS...)."""


@dataclass(frozen=True)
class VectorPoint:
    """One point to upsert: deterministic id, vector, metadata payload."""

    id: str
    vector: Sequence[float]
    payload: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScoredPoint:
    """One search hit: point id, server score, and (metadata) payload."""

    id: str
    score: float
    payload: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CollectionInfo:
    name: str
    points_count: int
    vector_dimension: int | None
    distance: str | None
    payload_indexed_fields: tuple[str, ...]


@runtime_checkable
class VectorIndexProvider(Protocol):
    """The subset of Qdrant the indexing layer depends on."""

    def is_available(self) -> bool: ...

    def collection_info(self, collection_name: str) -> CollectionInfo | None: ...

    def create_collection(
        self, collection_name: str, *, dimension: int, distance: str = "cosine"
    ) -> None: ...

    def ensure_payload_indexes(
        self, collection_name: str, fields: Mapping[str, str]
    ) -> None: ...

    def upsert_points(
        self, collection_name: str, points: Sequence[VectorPoint], *, wait: bool = True
    ) -> None: ...

    def count_points(
        self,
        collection_name: str,
        *,
        document_id: str | None = None,
        index_version: str | None = None,
    ) -> int: ...

    def search_points(
        self,
        collection_name: str,
        vector: Sequence[float],
        *,
        limit: int,
        document_ids: Sequence[str] | None = None,
        origin: str | None = None,
    ) -> list[ScoredPoint]:
        """Server-side vector search with metadata filters (best first)."""
        ...

    def list_aliases(self) -> dict[str, str]:
        """Map alias name -> collection name."""
        ...

    def alias_target(self, alias_name: str) -> str | None:
        """Collection ``alias_name`` currently points to, if any."""
        ...

    def set_alias(self, alias_name: str, collection_name: str) -> None:
        """Atomically point ``alias_name`` at ``collection_name``."""
        ...


def _urllib_transport(
    method: str,
    url: str,
    payload: dict[str, object] | list[dict[str, object]] | None,
    timeout: float,
) -> tuple[int, dict[str, object]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
            status = int(response.status)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {}
        return int(exc.code), parsed if isinstance(parsed, dict) else {}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise QdrantUnavailable(f"cannot reach Qdrant at {url}: {exc}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise QdrantError(f"Qdrant returned a non-JSON response from {url}") from exc
    if not isinstance(body, dict):
        raise QdrantError(f"Qdrant returned a non-object JSON response from {url}")
    return status, body


class QdrantVectorIndex:
    """Thin, typed client for a local Qdrant server (REST, server mode)."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: Transport | None = None,
        timeout: float = 30.0,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be > 0 seconds")
        self._settings = settings
        self._transport: Transport = transport or _urllib_transport
        self._timeout = timeout

    @property
    def settings(self) -> Settings:
        return self._settings

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, object] | None = None,
        *,
        query: str = "",
    ) -> tuple[int, dict[str, object]]:
        url = f"{self._settings.qdrant_url}{path}{query}"
        return self._transport(method, url, payload, self._timeout)

    def _call(
        self,
        method: str,
        path: str,
        payload: dict[str, object] | None = None,
        *,
        query: str = "",
    ) -> dict[str, object]:
        status, body = self._request(method, path, payload, query=query)
        if status != 200:
            detail = body.get("error") or body.get("message")
            suffix = f": {detail}" if isinstance(detail, str) and detail else ""
            raise QdrantError(
                f"Qdrant {method} {path} returned HTTP {status}{suffix}", status=status
            )
        return body

    # -- health / inspection ---------------------------------------------------

    def is_available(self) -> bool:
        """True iff ``GET /readyz`` answers 200. Never raises for outages."""
        try:
            status, _body = self._request("GET", "/readyz")
        except QdrantError:  # includes QdrantUnavailable
            return False
        return status == 200

    def list_collections(self) -> list[str]:
        body = self._call("GET", "/collections")
        result = body.get("result")
        if not isinstance(result, Mapping):
            raise QdrantError("Qdrant /collections response has no result object")
        collections = result.get("collections")
        if not isinstance(collections, list):
            raise QdrantError("Qdrant /collections response has no collections list")
        names: list[str] = []
        for entry in collections:
            name = entry.get("name") if isinstance(entry, Mapping) else None
            if not isinstance(name, str):
                raise QdrantError("Qdrant /collections contains a malformed entry")
            names.append(name)
        return names

    def collection_info(self, collection_name: str) -> CollectionInfo | None:
        """Return inspected collection state, or ``None`` when it does not exist."""
        status, body = self._request("GET", f"/collections/{collection_name}")
        if status == 404:
            return None
        if status != 200:
            detail = body.get("error") or body.get("message")
            suffix = f": {detail}" if isinstance(detail, str) and detail else ""
            raise QdrantError(
                f"Qdrant GET /collections/{collection_name} returned "
                f"HTTP {status}{suffix}",
                status=status,
            )
        result = body.get("result")
        if result is None:
            return None
        if not isinstance(result, Mapping):
            raise QdrantError(
                f"Qdrant collection {collection_name!r} info is malformed"
            )
        points_count = result.get("points_count")
        if not isinstance(points_count, int) or isinstance(points_count, bool):
            raise QdrantError(
                f"Qdrant collection {collection_name!r} info lacks a points count"
            )
        dimension: int | None = None
        distance: str | None = None
        config = result.get("config")
        params = config.get("params") if isinstance(config, Mapping) else None
        vectors = params.get("vectors") if isinstance(params, Mapping) else None
        if isinstance(vectors, Mapping):
            size = vectors.get("size")
            if isinstance(size, int) and not isinstance(size, bool):
                dimension = size
            dist = vectors.get("distance")
            if isinstance(dist, str):
                distance = dist.lower()
        indexed_fields: tuple[str, ...] = ()
        schema = result.get("payload_schema")
        if isinstance(schema, Mapping):
            indexed_fields = tuple(sorted(str(key) for key in schema))
        return CollectionInfo(
            name=collection_name,
            points_count=points_count,
            vector_dimension=dimension,
            distance=distance,
            payload_indexed_fields=indexed_fields,
        )

    # -- collection / schema management -----------------------------------------

    def create_collection(
        self, collection_name: str, *, dimension: int, distance: str = "cosine"
    ) -> None:
        """Create a collection. Raises ``QdrantError`` (409) if it exists."""
        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension <= 0
        ):
            raise ValueError("dimension must be a positive integer")
        api_distance = _DISTANCES.get(distance.lower())
        if api_distance is None:
            raise ValueError(
                f"distance must be one of {sorted(_DISTANCES)}, got {distance!r}"
            )
        self._call(
            "PUT",
            f"/collections/{collection_name}",
            {"vectors": {"size": dimension, "distance": api_distance}},
        )

    def ensure_payload_indexes(
        self, collection_name: str, fields: Mapping[str, str]
    ) -> None:
        """Create payload indexes (idempotent in Qdrant) for filter fields."""
        for field_name, field_type in fields.items():
            if field_type not in _PAYLOAD_INDEX_TYPES:
                raise ValueError(
                    f"unsupported payload index type {field_type!r} for {field_name!r}"
                )
            self._call(
                "PUT",
                f"/collections/{collection_name}/index",
                {
                    "field_name": field_name,
                    "field_schema": {"type": field_type},
                },
            )

    def delete_collection(self, collection_name: str) -> None:
        """Delete a collection.

        Application code never calls this on user data. It exists so a
        test/admin can remove resources it explicitly created itself
        (e.g. an integration test's temporary collection).
        """
        self._call("DELETE", f"/collections/{collection_name}")

    # -- points ------------------------------------------------------------------

    def upsert_points(
        self,
        collection_name: str,
        points: Sequence[VectorPoint],
        *,
        wait: bool = True,
    ) -> None:
        """Upsert a bounded batch of points by deterministic id.

        With ``wait=True`` (the default) Qdrant applies the writes
        before responding, so a subsequent exact count verifies them.
        Re-upserting the same ids overwrites in place — retries converge.
        """
        if not points:
            raise ValueError("points must contain at least one point")
        serialized: list[dict[str, object]] = []
        for point in points:
            if not point.id:
                raise ValueError("point id must be a non-empty string")
            vector = list(point.vector)
            if not vector or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in vector
            ):
                raise ValueError(
                    f"point {point.id!r} vector must be non-empty, numeric, finite"
                )
            serialized.append(
                {
                    "id": point.id,
                    "vector": [float(value) for value in vector],
                    "payload": dict(point.payload),
                }
            )
        self._call(
            "PUT",
            f"/collections/{collection_name}/points",
            {"points": serialized},
            query="?wait=true" if wait else "?wait=false",
        )

    def count_points(
        self,
        collection_name: str,
        *,
        document_id: str | None = None,
        index_version: str | None = None,
    ) -> int:
        """Exact point count, optionally filtered by document/index version."""
        must: list[dict[str, object]] = []
        if document_id is not None:
            must.append({"key": "document_id", "match": {"value": document_id}})
        if index_version is not None:
            must.append({"key": "index_version", "match": {"value": index_version}})
        payload: dict[str, object] = {"exact": True}
        if must:
            payload["filter"] = {"must": must}
        body = self._call(
            "POST", f"/collections/{collection_name}/points/count", payload
        )
        result = body.get("result")
        count = result.get("count") if isinstance(result, Mapping) else None
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise QdrantError("Qdrant count response has no valid count")
        return count

    def search_points(
        self,
        collection_name: str,
        vector: Sequence[float],
        *,
        limit: int,
        document_ids: Sequence[str] | None = None,
        origin: str | None = None,
    ) -> list[ScoredPoint]:
        """Search by vector, returning point ids + scores (best first).

        ``collection_name`` may be a validated alias (Qdrant resolves
        it server-side); callers must validate it points at the active
        collection before searching. Filters are applied server-side;
        payloads (metadata only) are returned so callers can map point
        ids back to chunk ids — full text is never stored here and
        must be re-fetched from SQLite.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        vector_list = list(vector)
        if not vector_list or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in vector_list
        ):
            raise ValueError("query vector must be non-empty, numeric, and finite")
        must: list[dict[str, object]] = []
        if document_ids:
            must.append({"key": "document_id", "match": {"any": list(document_ids)}})
        if origin is not None:
            must.append({"key": "origin", "match": {"value": origin}})
        payload: dict[str, object] = {
            "vector": [float(value) for value in vector_list],
            "limit": limit,
            "with_payload": True,
        }
        if must:
            payload["filter"] = {"must": must}
        body = self._call(
            "POST", f"/collections/{collection_name}/points/search", payload
        )
        result = body.get("result")
        if not isinstance(result, list):
            raise QdrantError("Qdrant search response has no result list")
        points: list[ScoredPoint] = []
        for entry in result:
            if not isinstance(entry, Mapping):
                raise QdrantError("Qdrant search result contains a malformed hit")
            point_id = entry.get("id")
            score = entry.get("score")
            point_payload = entry.get("payload")
            if (
                not isinstance(point_id, str)
                or isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
                or (
                    point_payload is not None and not isinstance(point_payload, Mapping)
                )
            ):
                raise QdrantError("Qdrant search result contains a malformed hit")
            points.append(
                ScoredPoint(
                    id=point_id,
                    score=float(score),
                    payload=dict(point_payload) if point_payload else {},
                )
            )
        return points

    # -- aliases -------------------------------------------------------------------

    def list_aliases(self) -> dict[str, str]:
        """Map of alias name -> collection name."""
        body = self._call("GET", "/collections/aliases")
        result = body.get("result")
        if not isinstance(result, Mapping):
            raise QdrantError("Qdrant aliases response has no result object")
        entries = result.get("collection_aliases")
        if not isinstance(entries, list):
            raise QdrantError("Qdrant aliases response has no collection_aliases list")
        aliases: dict[str, str] = {}
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise QdrantError("Qdrant aliases response contains a malformed entry")
            collection_name = entry.get("collection_name")
            alias_name = entry.get("alias_name")
            if not isinstance(collection_name, str) or not isinstance(alias_name, str):
                raise QdrantError("Qdrant aliases response contains a malformed entry")
            aliases[alias_name] = collection_name
        return aliases

    def alias_target(self, alias_name: str) -> str | None:
        """Collection ``alias_name`` currently points to, if any."""
        return self.list_aliases().get(alias_name)

    def set_alias(self, alias_name: str, collection_name: str) -> None:
        """Atomically point ``alias_name`` at ``collection_name``.

        Sent as one alias-update action list (delete existing alias,
        then create) so Qdrant applies the switch atomically — there
        is no window where the alias is missing or half-switched.
        """
        actions: list[dict[str, object]] = []
        if alias_name in self.list_aliases():
            actions.append({"delete_alias": {"alias_name": alias_name}})
        actions.append(
            {
                "create_alias": {
                    "collection_name": collection_name,
                    "alias_name": alias_name,
                }
            }
        )
        # One request whose body is the bare action list: Qdrant
        # validates and applies the whole list atomically.
        url = f"{self._settings.qdrant_url}/collections/aliases"
        status, body = self._transport("PUT", url, actions, self._timeout)
        if status != 200:
            detail = body.get("error") or body.get("message")
            suffix = f": {detail}" if isinstance(detail, str) and detail else ""
            raise QdrantError(
                f"Qdrant PUT /collections/aliases returned HTTP {status}{suffix}",
                status=status,
            )

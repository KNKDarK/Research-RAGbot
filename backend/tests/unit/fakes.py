"""Fake embedding + vector-index providers for Phase 3 unit tests.

These fakes implement the provider protocols with deterministic,
inspectable behaviour and injectable failures. No network, no models,
no GPU. Failure knobs let tests exercise exact recovery boundaries
(partial upserts, mid-operation dimension changes, outages).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

from ragbot.providers.base import GenerationChunk
from ragbot.providers.embedding import EmbeddingRuntimeUnavailable
from ragbot.providers.qdrant import (
    CollectionInfo,
    QdrantError,
    QdrantUnavailable,
    ScoredPoint,
    VectorPoint,
)


def _deterministic_vector(text: str, dimension: int) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    values: list[float] = []
    counter = 0
    while len(values) < dimension:
        block = hashlib.sha256(digest + counter.to_bytes(2, "big")).digest()
        values.extend((byte / 127.5) - 1.0 for byte in block)
        counter += 1
    return values[:dimension]


class FakeEmbedder:
    """EmbeddingProvider double with deterministic vectors + failures."""

    provider_name = "fake-embedder"
    input_serialization = "verbatim-text-v1"
    normalization = "none-provider-returned-v1"

    def __init__(
        self,
        dimension: int = 4,
        *,
        available: bool = True,
        model: str = "fake-embed",
    ) -> None:
        self.dimension = dimension
        self.available = available
        self.model = model
        self.calls: list[list[str]] = []
        self.fail_on_calls: dict[int, BaseException] = {}
        self.dimension_schedule: list[int] = []
        self.nan_marker: str | None = None

    @property
    def model_id(self) -> str:
        return self.model

    def is_available(self) -> bool:
        return self.available

    def embed(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> list[list[float]]:
        self.calls.append(list(texts))
        if not self.available:
            raise EmbeddingRuntimeUnavailable("fake embedder is unavailable")
        call_number = len(self.calls)
        failure = self.fail_on_calls.get(call_number)
        if failure is not None:
            raise failure
        dimension = (
            self.dimension_schedule.pop(0)
            if self.dimension_schedule
            else self.dimension
        )
        vectors: list[list[float]] = []
        for text in texts:
            vector = _deterministic_vector(text, dimension)
            if self.nan_marker is not None and self.nan_marker in text:
                vector = [math.nan] * dimension
            vectors.append(vector)
        return vectors

    def unavailable(self) -> EmbeddingRuntimeUnavailable:
        return EmbeddingRuntimeUnavailable("fake embedder is down")


class FakeVectorIndex:
    """VectorIndexProvider double: in-memory collections/aliases."""

    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self.collections: dict[str, dict[str, Any]] = {}
        self.aliases: dict[str, str] = {}
        self.upsert_calls: list[tuple[str, list[VectorPoint]]] = []
        self.fail_upsert_calls: dict[int, BaseException] = {}
        self.search_calls: list[tuple[str, list[float], dict[str, Any]]] = []
        self.fail_search_calls: dict[int, BaseException] = {}
        self.drop_upserts = False

    # -- inspection ---------------------------------------------------------------

    def is_available(self) -> bool:
        return self.available

    def collection_info(self, collection_name: str) -> CollectionInfo | None:
        entry = self.collections.get(collection_name)
        if entry is None:
            return None
        return CollectionInfo(
            name=collection_name,
            points_count=len(entry["points"]),
            vector_dimension=entry["dimension"],
            distance=entry["distance"],
            payload_indexed_fields=tuple(sorted(entry["payload_indexes"])),
        )

    def list_collections(self) -> list[str]:
        return sorted(self.collections)

    # -- schema ----------------------------------------------------------------------

    def create_collection(
        self, collection_name: str, *, dimension: int, distance: str = "cosine"
    ) -> None:
        if collection_name in self.collections:
            raise QdrantError(
                f"collection {collection_name!r} already exists", status=409
            )
        self.collections[collection_name] = {
            "dimension": dimension,
            "distance": distance.lower(),
            "points": {},
            "payload_indexes": set(),
        }

    def ensure_payload_indexes(
        self, collection_name: str, fields: Mapping[str, str]
    ) -> None:
        entry = self.collections[collection_name]
        entry["payload_indexes"].update(fields)

    def delete_collection(self, collection_name: str) -> None:
        self.collections.pop(collection_name, None)
        self.aliases = {
            alias: target
            for alias, target in self.aliases.items()
            if target != collection_name
        }

    # -- points ------------------------------------------------------------------------

    def upsert_points(
        self,
        collection_name: str,
        points: Sequence[VectorPoint],
        *,
        wait: bool = True,
    ) -> None:
        call_number = len(self.upsert_calls) + 1
        self.upsert_calls.append((collection_name, list(points)))
        failure = self.fail_upsert_calls.get(call_number)
        if failure is not None:
            raise failure
        if self.drop_upserts:
            return
        entry = self.collections[collection_name]
        for point in points:
            entry["points"][point.id] = point

    def count_points(
        self,
        collection_name: str,
        *,
        document_id: str | None = None,
        index_version: str | None = None,
    ) -> int:
        entry = self.collections.get(collection_name)
        if entry is None:
            raise QdrantError(f"collection {collection_name!r} not found", status=404)
        count = 0
        for point in entry["points"].values():
            if (
                document_id is not None
                and point.payload.get("document_id") != document_id
            ):
                continue
            if (
                index_version is not None
                and point.payload.get("index_version") != index_version
            ):
                continue
            count += 1
        return count

    def search_points(
        self,
        collection_name: str,
        vector: Sequence[float],
        *,
        limit: int = 10,
        document_ids: Sequence[str] | None = None,
        origin: str | None = None,
    ) -> list[ScoredPoint]:
        """In-memory cosine search with the same semantics as the client."""
        if not self.available:
            raise QdrantUnavailable("fake vector index is unavailable")
        call_number = len(self.search_calls) + 1
        self.search_calls.append(
            (
                collection_name,
                [float(value) for value in vector],
                {"limit": limit, "document_ids": document_ids, "origin": origin},
            )
        )
        failure = self.fail_search_calls.get(call_number)
        if failure is not None:
            raise failure
        target = self.aliases.get(collection_name, collection_name)
        entry = self.collections.get(target)
        if entry is None:
            raise QdrantError(f"collection {collection_name!r} not found", status=404)
        query = [float(value) for value in vector]
        if len(query) != entry["dimension"]:
            raise QdrantError(
                "query vector dimension does not match collection", status=400
            )
        query_norm = math.sqrt(sum(value * value for value in query)) or 1.0
        scored: list[ScoredPoint] = []
        for point in entry["points"].values():
            if document_ids and point.payload.get("document_id") not in document_ids:
                continue
            if origin is not None and point.payload.get("origin") != origin:
                continue
            vector_values = [float(value) for value in point.vector]
            point_norm = math.sqrt(sum(v * v for v in vector_values)) or 1.0
            similarity = sum(
                q * v for q, v in zip(query, vector_values, strict=True)
            ) / (query_norm * point_norm)
            scored.append(
                ScoredPoint(id=point.id, score=similarity, payload=dict(point.payload))
            )
        scored.sort(key=lambda hit: (-hit.score, hit.id))
        return scored[:limit]

    def points_in(self, collection_name: str) -> dict[str, VectorPoint]:
        entry = self.collections.get(collection_name)
        return dict(entry["points"]) if entry is not None else {}

    # -- aliases -------------------------------------------------------------------------

    def list_aliases(self) -> dict[str, str]:
        return dict(self.aliases)

    def alias_target(self, alias_name: str) -> str | None:
        return self.aliases.get(alias_name)

    def set_alias(self, alias_name: str, collection_name: str) -> None:
        self.aliases[alias_name] = collection_name


class FakeReranker:
    """RerankerProvider double (Phase 5B) with scripted scores/failures.

    ``scores`` maps a text marker to the score returned for texts
    containing it (default 0.0); ``score_fn`` overrides entirely.
    Records every call so tests can assert bounded top-N behaviour
    and that disabled reranking never calls the provider.
    """

    def __init__(
        self,
        *,
        available: bool = True,
        scores: dict[str, float] | None = None,
        score_fn: Any = None,
        fail_with: BaseException | None = None,
    ) -> None:
        self.available = available
        self._scores = scores or {}
        self._score_fn = score_fn
        self._fail_with = fail_with
        self.calls: list[tuple[str, list[str]]] = []

    def is_available(self) -> bool:
        return self.available

    def availability_error(self) -> str | None:
        return None if self.available else "fake reranker marked unavailable"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        if self._fail_with is not None:
            raise self._fail_with
        if self._score_fn is not None:
            return [float(self._score_fn(query, text)) for text in texts]
        results: list[float] = []
        for text in texts:
            value = 0.0
            for marker, score in self._scores.items():
                if marker in text:
                    value = score
            results.append(value)
        return results


class FakeGenerationProvider:
    """GenerationProvider double with a scripted fragment sequence.

    Script items are either text fragments (yielded in order) or
    exception instances (raised at that point). ``gate``, when given,
    is waited on before the fragment that follows it in ``script`` —
    used to hold a stream open deterministically in concurrency and
    cancellation tests. ``closed`` records that the stream generator
    was closed/exhausted (its ``finally`` ran).
    """

    def __init__(
        self,
        script: list[str | BaseException] | None = None,
        *,
        info: dict[str, object] | None = None,
    ) -> None:
        self.script: list[str | BaseException] = (
            list(script) if script is not None else ["fake answer"]
        )
        self.info: dict[str, object] = info or {"eval_count": 7}
        self.prompts: list[str] = []
        self.calls = 0
        self.closed = False
        self.model_id = "fake-qwen:2b"
        self.gate = None  # threading.Event | None, set by tests

    def generate(self, prompt: str) -> str:
        return "".join(self._generate_stream(prompt, record=False))

    def generate_stream(self, prompt: str):  # type: ignore[no-untyped-def]
        yield from self._generate_stream(prompt, record=True)

    def _generate_stream(self, prompt: str, *, record: bool):  # type: ignore[no-untyped-def]
        if record:
            self.calls += 1
            self.prompts.append(prompt)
        try:
            for item in self.script:
                if isinstance(item, BaseException):
                    raise item
                if self.gate is not None:
                    self.gate.wait(timeout=10)
                yield GenerationChunk(text=item)
            yield GenerationChunk(text="", done=True, info=dict(self.info))
        finally:
            self.closed = True

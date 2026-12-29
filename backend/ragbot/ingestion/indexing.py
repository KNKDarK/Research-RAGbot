"""BGE-M3 embedding + Qdrant indexing service (Phase 3).

Moves documents ``awaiting_indexing -> embedding -> indexing ->
ready`` only after their vectors are verifiably present in the
*active* Qdrant collection. There is no distributed transaction
across SQLite and Qdrant; the protocol instead is:

* deterministic point ids (uuid5 of index version + chunk id) and
  idempotent upserts — a retry after any failure converges on the
  same final points, never duplicates;
* orphaned vectors (Qdrant success, SQLite failure) are safe and
  preferred over falsely reporting readiness — ``ready`` is written
  only after an exact Qdrant count verifies the points;
* versioned collections are named from a fingerprint of everything
  that affects vector compatibility (embedding model/provider,
  discovered dimension, distance, input serialization/normalization,
  parser/chunker/tokenizer versions, chunking sizes, payload schema).
  Mismatched configuration fails with a rebuild-required error and
  never writes into the active collection;
* activation/rebuild recover from crashes at the alias/SQLite
  boundary via :meth:`IndexingService.reconcile_pending_activation`
  (see ``specs/phase-3-indexing/spec.md` for the boundary table).

Chunk text never leaves SQLite: Qdrant payloads carry only
filterable metadata (ids, origin, page range, model, index version).
The Phase 2 word-token chunking approximation is unchanged and is
recorded honestly in the fingerprint components.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sqlite3
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ragbot.config import Settings
from ragbot.ingestion.chunking import CHUNKER_VERSION
from ragbot.ingestion.parser import KNOWN_PARSER_VERSIONS
from ragbot.providers.base import EmbeddingProvider
from ragbot.providers.embedding import (
    EMBED_INPUT_SERIALIZATION,
    EMBED_NORMALIZATION,
    EmbeddingProviderError,
    EmbeddingRuntimeUnavailable,
    bundle_embedding_identity,
)
from ragbot.providers.qdrant import (
    QdrantError,
    QdrantUnavailable,
    VectorIndexProvider,
    VectorPoint,
)
from ragbot.runtime.leases import BackgroundGate
from ragbot.runtime.metrics import RuntimeMetrics
from ragbot.storage.catalog import IndexManifestRepository, SettingsRepository
from ragbot.storage.database import Database, utc_now_iso
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.jobs import IngestionJobRepository
from ragbot.storage.records import ChunkRecord, IndexManifestRecord, IndexManifestStatus
from ragbot.storage.states import DocumentStatus, IngestionJobStatus

__all__ = [
    "DISTANCE",
    "PAYLOAD_INDEX_FIELDS",
    "PAYLOAD_SCHEMA_VERSION",
    "TOKENIZER_STRATEGY",
    "IndexComponents",
    "IndexMismatchError",
    "IndexUnavailableError",
    "IndexingError",
    "IndexingService",
    "LeaseLostError",
    "RebuildRefusedError",
    "build_components",
    "build_point_payload",
    "collection_name_for",
    "index_version_for",
    "point_id_for",
]

logger = logging.getLogger("ragbot.ingestion.indexing")

#: Vector distance for every versioned collection (explicitly chosen,
#: recorded in the fingerprint, never changed silently).
DISTANCE = "cosine"

#: Qdrant payload schema version recorded in the fingerprint.
PAYLOAD_SCHEMA_VERSION = "v1"

#: Tokenizer strategy identifier. This is the Phase 2 word-token
#: approximation (maximal ``\\w+`` runs or single non-word/non-space
#: characters), NOT a model BPE tokenizer — recorded honestly so a
#: future real tokenizer is a visible fingerprint change.
TOKENIZER_STRATEGY = "word-token-v1"

#: Fixed text embedded once to discover the model's vector dimension.
#: The dimension is never hard-coded assumption (BGE-M3 is 1024 today,
#: but the code must survive a model swap). The probe vector itself is
#: discarded; only its length is used.
DIMENSION_PROBE_TEXT = "The quick brown fox jumps over the lazy dog."

#: Payload fields indexed in Qdrant for filtering (keyword/integer).
PAYLOAD_INDEX_FIELDS: dict[str, str] = {
    "chunk_id": "keyword",
    "document_id": "keyword",
    "parent_id": "keyword",
    "collection_id": "keyword",
    "origin": "keyword",
    "page_start": "integer",
    "page_end": "integer",
    "embedding_model": "keyword",
    "index_version": "keyword",
}

_MAINTENANCE_KEY = "indexing.maintenance_mode"
_POINT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "ragbot.point.v1")

#: Fingerprint keys whose change requires re-chunking (new chunk text),
#: as opposed to merely re-embedding existing chunks at rebuild time.
_RECHUNK_KEYS = (
    "parser_versions",
    "chunker_version",
    "tokenizer",
    "child_chunk_size",
    "child_chunk_overlap",
    "parent_target_size",
)


class LeaseLostError(RuntimeError):
    """This worker no longer owns the job lease; abort without failing it."""


class IndexingError(RuntimeError):
    """Indexing cannot proceed/completed for an actionable reason."""


class IndexUnavailableError(IndexingError):
    """A required external service is temporarily unavailable.

    Raised only *before* any state transition, so the caller may
    safely defer (release the lease, keep the document parked at
    ``awaiting_indexing``) and retry on a later pass.
    """


class IndexMismatchError(IndexingError):
    """Configured embedding/index behaviour conflicts with the active manifest."""

    rebuild_required = True


class RebuildRefusedError(IndexingError):
    """The requested rebuild cannot be performed safely."""


@dataclass(frozen=True)
class IndexComponents:
    """Everything that affects vector compatibility (the fingerprint input)."""

    embedding_provider: str
    embedding_model: str
    distance: str
    dimension: int | None
    input_serialization: str
    normalization: str
    parser_versions: tuple[str, ...]
    chunker_version: str
    tokenizer: str
    child_chunk_size: int
    child_chunk_overlap: int
    parent_target_size: int
    payload_schema: str
    embedding_extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_dimension: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "distance": self.distance,
            "input_serialization": self.input_serialization,
            "normalization": self.normalization,
            "parser_versions": list(self.parser_versions),
            "chunker_version": self.chunker_version,
            "tokenizer": self.tokenizer,
            "child_chunk_size": self.child_chunk_size,
            "child_chunk_overlap": self.child_chunk_overlap,
            "parent_target_size": self.parent_target_size,
            "payload_schema": self.payload_schema,
            "embedding_extra": dict(self.embedding_extra),
        }
        if include_dimension:
            data["dimension"] = self.dimension
        return data

    def rechunk_dict(self) -> dict[str, Any]:
        data = self.to_dict(include_dimension=False)
        return {key: data[key] for key in _RECHUNK_KEYS}


def build_components(
    settings: Settings,
    *,
    dimension: int | None,
    embedding_provider: str = "embedded_local",
    embedding_model: str | None = None,
    input_serialization: str = EMBED_INPUT_SERIALIZATION,
    normalization: str | None = None,
    embedding_extra: dict[str, Any] | None = None,
) -> IndexComponents:
    """Fingerprint components for a configuration (no provider contact).

    The indexing service passes the embedder's declared identity; the
    health endpoint derives identity from the bundle manifest only
    (parse, no hashing, no model load). An unparseable/absent bundle
    yields an identity that cannot match any stored index.
    """
    if embedding_model is None or embedding_extra is None or normalization is None:
        manifest_model, manifest_extra, manifest_norm = bundle_embedding_identity(
            settings.resolved_runtime_bundle_dir
        )
        if embedding_model is None:
            embedding_model = manifest_model or "unconfigured"
        if embedding_extra is None:
            embedding_extra = manifest_extra
        if normalization is None:
            normalization = manifest_norm
    return IndexComponents(
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
        distance=DISTANCE,
        dimension=dimension,
        input_serialization=input_serialization,
        normalization=normalization,
        parser_versions=KNOWN_PARSER_VERSIONS,
        chunker_version=CHUNKER_VERSION,
        tokenizer=TOKENIZER_STRATEGY,
        child_chunk_size=settings.child_chunk_size,
        child_chunk_overlap=settings.child_chunk_overlap,
        parent_target_size=settings.parent_target_size,
        payload_schema=PAYLOAD_SCHEMA_VERSION,
        embedding_extra=dict(embedding_extra),
    )


def index_version_for(components: IndexComponents) -> str:
    """Deterministic index version id from the fingerprint components."""
    if components.dimension is None:
        raise IndexingError(
            "cannot fingerprint an index without a discovered vector dimension"
        )
    canonical = json.dumps(
        components.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"idx-{digest[:16]}"


def collection_name_for(index_version: str) -> str:
    """Safe Qdrant collection name derived from the index version."""
    return f"ragbot-{index_version}"


def point_id_for(chunk_id: str, index_version: str) -> str:
    """Deterministic Qdrant point id (valid UUID) for one chunk."""
    return str(uuid.uuid5(_POINT_NAMESPACE, f"ragbot-point:{index_version}:{chunk_id}"))


def build_point_payload(
    chunk: ChunkRecord, *, embedding_model: str, index_version: str
) -> dict[str, Any]:
    """Filterable Qdrant payload for one chunk — metadata only, no text."""
    payload: dict[str, Any] = {
        "chunk_id": chunk.id,
        "document_id": chunk.document_id,
        "collection_id": chunk.collection_id,
        "origin": chunk.origin.value,
        "embedding_model": embedding_model,
        "index_version": index_version,
    }
    if chunk.parent_id is not None:
        payload["parent_id"] = chunk.parent_id
    if chunk.page_start is not None:
        payload["page_start"] = chunk.page_start
    if chunk.page_end is not None:
        payload["page_end"] = chunk.page_end
    return payload


def _is_transient(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (
            EmbeddingRuntimeUnavailable,
            QdrantUnavailable,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return True
    status = getattr(exc, "status", None)
    return isinstance(status, int) and status >= 500


class IndexingService:
    """Embeds + indexes parked documents; owns activation and rebuilds."""

    def __init__(
        self,
        database: Database,
        settings: Settings,
        embedder: EmbeddingProvider,
        vector_index: VectorIndexProvider,
        *,
        file_store: ContentAddressedFileStore | None = None,
        background_gate: BackgroundGate | None = None,
        metrics: RuntimeMetrics | None = None,
    ) -> None:
        self._database = database
        self._settings = settings
        self._embedder = embedder
        self._vector_index = vector_index
        self._documents = DocumentRepository(database)
        self._jobs = IngestionJobRepository(database)
        self._manifests = IndexManifestRepository(database)
        self._kv = SettingsRepository(database)
        self._background_gate = background_gate
        self._metrics = metrics
        self._file_store = file_store or ContentAddressedFileStore(
            settings.resolved_files_dir
        )
        self._probed_dimension: int | None = None

    # -- fingerprint components --------------------------------------------------

    def _components(self, *, dimension: int | None) -> IndexComponents:
        return build_components(
            self._settings,
            dimension=dimension,
            embedding_provider=str(
                getattr(self._embedder, "provider_name", "embedded_local")
            ),
            embedding_model=getattr(self._embedder, "model_id", None)
            or getattr(self._embedder, "model", None),
            input_serialization=str(
                getattr(
                    self._embedder, "input_serialization", EMBED_INPUT_SERIALIZATION
                )
            ),
            normalization=str(
                getattr(self._embedder, "normalization", EMBED_NORMALIZATION)
            ),
            embedding_extra=dict(
                getattr(self._embedder, "fingerprint_extra", {}) or {}
            ),
        )

    def _validate_vectors(
        self,
        vectors: Any,
        expected_count: int,
        *,
        expected_dimension: int | None = None,
        context: str = "embedding",
    ) -> list[list[float]]:
        """Service-side defense in depth (providers validate too)."""
        if not isinstance(vectors, Sequence) or len(vectors) != expected_count:
            raise IndexingError(
                f"{context}: expected {expected_count} vector(s), "
                f"got {len(vectors) if isinstance(vectors, Sequence) else 'non-sequence'}"
            )
        result: list[list[float]] = []
        dimension: int | None = expected_dimension
        for vector in vectors:
            if (
                not isinstance(vector, Sequence)
                or isinstance(vector, (str, bytes))
                or not vector
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    for value in vector
                )
            ):
                raise IndexingError(f"{context}: malformed or non-finite vector")
            if dimension is None:
                dimension = len(vector)
            elif len(vector) != dimension:
                raise IndexingError(
                    f"{context}: inconsistent dimensions "
                    f"(expected {dimension}, got {len(vector)}); aborting before "
                    "any partial state is trusted — check the embedding model"
                )
            result.append([float(value) for value in vector])
        return result

    def probe_dimension(self) -> int:
        """Discover the embedding dimension with one probe embedding (cached)."""
        if self._probed_dimension is not None:
            return self._probed_dimension
        try:
            raw = self._embedder.embed([DIMENSION_PROBE_TEXT])
        except (EmbeddingProviderError, QdrantError) as exc:
            if _is_transient(exc):
                raise IndexUnavailableError(
                    f"embedding provider unavailable while probing dimension: {exc}"
                ) from exc
            raise IndexingError(f"embedding dimension probe failed: {exc}") from exc
        vectors = self._validate_vectors(raw, 1, context="dimension probe")
        self._probed_dimension = len(vectors[0])
        return self._probed_dimension

    # -- maintenance mode ---------------------------------------------------------

    def maintenance_enabled(self) -> bool:
        return self._kv.get(_MAINTENANCE_KEY, False) is True

    def set_maintenance(self, enabled: bool) -> None:
        if enabled:
            self._kv.set(_MAINTENANCE_KEY, True)
        else:
            self._kv.delete(_MAINTENANCE_KEY)

    # -- collection helpers ---------------------------------------------------------

    def _ensure_collection(self, collection_name: str, dimension: int) -> None:
        """Create the versioned collection if absent; verify if present.

        An existing collection with incompatible configuration is
        refused loudly — never overwritten in place.
        """
        try:
            info = self._vector_index.collection_info(collection_name)
        except (EmbeddingProviderError, QdrantError) as exc:
            if _is_transient(exc):
                raise IndexUnavailableError(
                    f"Qdrant unavailable while inspecting {collection_name!r}: {exc}"
                ) from exc
            raise IndexingError(
                f"could not inspect collection {collection_name!r}: {exc}"
            ) from exc
        if info is None:
            try:
                self._vector_index.create_collection(
                    collection_name, dimension=dimension, distance=DISTANCE
                )
            except (EmbeddingProviderError, QdrantError) as exc:
                if _is_transient(exc):
                    raise IndexUnavailableError(
                        f"Qdrant unavailable while creating {collection_name!r}: {exc}"
                    ) from exc
                raise IndexingError(
                    f"could not create collection {collection_name!r}: {exc}"
                ) from exc
            info = self._vector_index.collection_info(collection_name)
            if info is None:
                raise IndexingError(
                    f"collection {collection_name!r} still missing after creation"
                )
        if info.vector_dimension != dimension or info.distance != DISTANCE:
            raise IndexingError(
                f"collection {collection_name!r} exists with incompatible config "
                f"(dimension={info.vector_dimension}, distance={info.distance!r}); "
                f"expected dimension={dimension}, distance={DISTANCE!r}. "
                "Refusing to overwrite it — remove/repair it explicitly, then retry"
            )
        try:
            self._vector_index.ensure_payload_indexes(
                collection_name, PAYLOAD_INDEX_FIELDS
            )
        except (EmbeddingProviderError, QdrantError) as exc:
            if _is_transient(exc):
                raise IndexUnavailableError(
                    f"Qdrant unavailable while indexing payload of "
                    f"{collection_name!r}: {exc}"
                ) from exc
            raise IndexingError(
                f"could not create payload indexes on {collection_name!r}: {exc}"
            ) from exc

    def _embed_texts(
        self, texts: list[str], *, expected_dimension: int
    ) -> list[list[float]]:
        try:
            raw = self._embedder.embed(texts)
        except (EmbeddingProviderError, QdrantError) as exc:
            raise IndexingError(f"embedding failed: {exc}") from exc
        return self._validate_vectors(
            raw, len(texts), expected_dimension=expected_dimension, context="embedding"
        )

    def _upsert(self, collection_name: str, points: list[VectorPoint]) -> None:
        try:
            self._vector_index.upsert_points(collection_name, points, wait=True)
        except (EmbeddingProviderError, QdrantError) as exc:
            raise IndexingError(
                f"Qdrant upsert into {collection_name!r} failed: {exc}"
            ) from exc

    # -- activation / reconciliation ----------------------------------------------

    def ensure_active_index(
        self, *, allow_activation: bool = True
    ) -> IndexManifestRecord:
        """Return the active manifest, activating/reconciling if needed.

        Raises ``IndexUnavailableError`` for transient outages (safe to
        defer), ``IndexMismatchError`` when current configuration
        conflicts with the active manifest (rebuild required), and
        ``IndexingError`` for drift an operator must resolve.
        """
        self.reconcile_pending_activation()
        active = self._manifests.get_active()
        if active is None:
            if not allow_activation:
                raise IndexingError(
                    "no active index manifest; run initial activation "
                    "(python -m ragbot.index_admin activate)"
                )
            return self._activate_initial()
        self._check_components_match(active)
        self._check_active_in_qdrant(active)
        return active

    def _check_components_match(self, active: IndexManifestRecord) -> None:
        stored = active.metadata.get("components")
        if not isinstance(stored, Mapping):
            raise IndexMismatchError(
                f"active index {active.index_version!r} has no recorded fingerprint "
                "components; a rebuild is required before indexing can continue"
            )
        now = self._components(dimension=active.vector_dimension).to_dict(
            include_dimension=False
        )
        stored_sans_dim = {
            key: value for key, value in stored.items() if key != "dimension"
        }
        if now != stored_sans_dim:
            changed = sorted(
                key
                for key in set(now) | set(stored_sans_dim)
                if now.get(key) != stored_sans_dim.get(key)
            )
            raise IndexMismatchError(
                f"embedding/index configuration conflicts with the active index "
                f"{active.index_version!r} (changed: {', '.join(changed)}; "
                f"active model={active.embedding_model!r}, configured "
                f"model={now.get('embedding_model')!r}). Refusing to write into "
                "the active collection — run an explicit rebuild "
                "(python -m ragbot.index_admin rebuild) or restore the "
                "previous configuration"
            )

    def _check_active_in_qdrant(self, active: IndexManifestRecord) -> None:
        try:
            available = self._vector_index.is_available()
        except (EmbeddingProviderError, QdrantError):
            available = False
        if not available:
            raise IndexUnavailableError(
                "Qdrant is unavailable; indexing deferred until it responds"
            )
        try:
            info = self._vector_index.collection_info(active.collection_name)
        except (EmbeddingProviderError, QdrantError) as exc:
            if _is_transient(exc):
                raise IndexUnavailableError(
                    f"Qdrant unavailable while inspecting the active collection: {exc}"
                ) from exc
            raise IndexingError(f"could not inspect active collection: {exc}") from exc
        if info is None:
            raise IndexingError(
                f"active collection {active.collection_name!r} is missing in Qdrant "
                "while SQLite claims it is active (Qdrant data reset?). "
                "Run an explicit rebuild to recreate it; refusing to guess"
            )
        if (
            active.vector_dimension is not None
            and info.vector_dimension != active.vector_dimension
        ):
            raise IndexingError(
                f"active collection {active.collection_name!r} has dimension "
                f"{info.vector_dimension}, manifest expects "
                f"{active.vector_dimension}; refusing to index into it"
            )
        try:
            target = self._vector_index.alias_target(
                self._settings.qdrant_collection_alias
            )
        except (EmbeddingProviderError, QdrantError) as exc:
            if _is_transient(exc):
                raise IndexUnavailableError(
                    f"Qdrant unavailable while checking the alias: {exc}"
                ) from exc
            raise IndexingError(f"could not check collection alias: {exc}") from exc
        if target != active.collection_name:
            raise IndexingError(
                f"alias {self._settings.qdrant_collection_alias!r} points to "
                f"{target!r}, not the active collection "
                f"{active.collection_name!r}; refusing to index until the drift "
                "is reconciled (restart the worker or run index_admin status)"
            )

    def _get_or_create_manifest(
        self,
        *,
        index_version: str,
        components: IndexComponents,
        collection_name: str,
        metadata: Mapping[str, Any],
    ) -> IndexManifestRecord:
        """Fetch the manifest for a version, creating/resuming it if needed.

        Two workers racing first activation both try to create; the
        UNIQUE(index_version) constraint picks one winner and the loser
        re-reads the winner's row (concurrent-activation safe). A failed
        build is reopened so rebuilds resume idempotently; other
        statuses are returned as-is for the caller to judge.
        """
        manifest = self._manifests.get_by_version(index_version)
        if manifest is None:
            try:
                return self._manifests.create_manifest(
                    manifest_id=str(uuid.uuid4()),
                    index_version=index_version,
                    embedding_model=components.embedding_model,
                    collection_name=collection_name,
                    vector_dimension=components.dimension,
                    metadata=dict(metadata),
                )
            except sqlite3.IntegrityError:
                manifest = self._manifests.get_by_version(index_version)
                if manifest is None:
                    raise IndexingError(
                        f"index manifest {index_version!r} could not be created "
                        "or read (concurrent activation race)"
                    ) from None
        if manifest.status is IndexManifestStatus.FAILED:
            return self._manifests.reopen_building(manifest.id)
        return manifest

    def _activate_initial(self) -> IndexManifestRecord:
        """Create + validate + alias + activate the first index version."""
        dimension = self.probe_dimension()
        components = self._components(dimension=dimension)
        index_version = index_version_for(components)
        collection_name = collection_name_for(index_version)
        self._ensure_collection(collection_name, dimension)
        manifest = self._get_or_create_manifest(
            index_version=index_version,
            components=components,
            collection_name=collection_name,
            metadata={
                "components": components.to_dict(),
                "alias": self._settings.qdrant_collection_alias,
                "distance": DISTANCE,
                "payload_schema": PAYLOAD_SCHEMA_VERSION,
                "validation": {"initial_activation": True},
            },
        )
        if manifest.status is IndexManifestStatus.ACTIVE:
            return manifest
        # Alias first, SQLite second: a crash in between leaves a
        # building manifest whose collection owns the alias, which
        # reconcile_pending_activation() completes deterministically.
        try:
            self._vector_index.set_alias(
                self._settings.qdrant_collection_alias, collection_name
            )
        except (EmbeddingProviderError, QdrantError) as exc:
            if _is_transient(exc):
                raise IndexUnavailableError(
                    f"Qdrant unavailable while setting the alias: {exc}"
                ) from exc
            raise IndexingError(f"could not set collection alias: {exc}") from exc
        activated = self._manifests.activate_manifest(manifest.id)
        info = self._vector_index.collection_info(collection_name)
        self._manifests.update_counts(
            activated.id,
            document_count=self._documents.count_documents(status=DocumentStatus.READY),
            vector_count=info.points_count if info is not None else 0,
        )
        logger.info(
            "activated initial index %s (collection=%s dimension=%s)",
            activated.index_version,
            collection_name,
            dimension,
        )
        return self._manifests.get_manifest(activated.id) or activated

    def reconcile_pending_activation(self) -> dict[str, Any]:
        """Finish activations interrupted between the alias op and SQLite.

        Detects (a) a building manifest whose collection already owns
        the alias → activate it; (b) an active manifest still carrying
        an ``activation_pending`` marker → restamp + clear the marker.
        Both clear rebuild maintenance mode. Read-only when Qdrant is
        unavailable (nothing is guessed).
        """
        actions: list[str] = []
        try:
            if not self._vector_index.is_available():
                return {
                    "reconciled": False,
                    "reason": "qdrant unavailable",
                    "actions": actions,
                }
            target = self._vector_index.alias_target(
                self._settings.qdrant_collection_alias
            )
        except (EmbeddingProviderError, QdrantError) as exc:
            if _is_transient(exc):
                return {
                    "reconciled": False,
                    "reason": f"qdrant unavailable: {exc}",
                    "actions": actions,
                }
            raise IndexingError(f"could not reconcile index activation: {exc}") from exc
        if target is None:
            return {"reconciled": False, "reason": "no alias set", "actions": actions}

        for manifest in self._manifests.list_manifests(
            status=IndexManifestStatus.BUILDING
        ):
            if manifest.collection_name != target:
                continue
            activated = self._manifests.activate_manifest(manifest.id)
            actions.append(f"activated manifest {activated.index_version}")
            self._finish_pending_restamp(activated, actions)

        active = self._manifests.get_active()
        if active is not None and active.collection_name == target:
            self._finish_pending_restamp(active, actions)
        return {"reconciled": bool(actions), "actions": actions}

    def _finish_pending_restamp(
        self, active: IndexManifestRecord, actions: list[str]
    ) -> None:
        pending = active.metadata.get("activation_pending")
        if not isinstance(pending, Mapping):
            return
        from_version = pending.get("from_index_version")
        if isinstance(from_version, str) and from_version:
            docs, chunks = self._documents.restamp_index_metadata(
                from_index_version=from_version,
                embedding_model=active.embedding_model,
                index_version=active.index_version,
            )
            actions.append(
                f"restamped {docs} document(s)/{chunks} chunk(s) "
                f"from {from_version} to {active.index_version}"
            )
        metadata = {
            key: value
            for key, value in active.metadata.items()
            if key != "activation_pending"
        }
        self._manifests.set_metadata(active.id, metadata)
        self.set_maintenance(False)
        actions.append("cleared activation marker and maintenance mode")

    # -- single-document indexing ----------------------------------------------------

    def index_document(self, *, job_id: str, document_id: str, worker_id: str) -> None:
        """Index one parked document to ``ready`` (lease held by caller)."""
        document = self._documents.get_document(document_id)
        if document is None:
            raise IndexingError(f"document {document_id!r} not found")
        if document.status is not DocumentStatus.AWAITING_INDEXING:
            raise IndexingError(
                f"document {document_id!r} is {document.status.value!r}, not "
                "'awaiting_indexing'; only parked documents are indexed here"
            )
        if document.storage_path is None:
            raise IndexingError(
                f"document {document_id!r} has no stored original file; re-import it"
            )
        if not self._file_store.path_for(document.storage_path).is_file():
            raise IndexingError(
                f"stored original for document {document_id!r} is missing at "
                f"{document.storage_path!r}; re-import the file"
            )
        parents = self._documents.list_parent_sections(document_id)
        chunks = self._documents.list_chunks(document_id)
        if not parents or not chunks:
            raise IndexingError(
                f"document {document_id!r} is incomplete "
                f"(parents={len(parents)}, chunks={len(chunks)}); "
                "parsing/chunking must complete before indexing"
            )
        if any(not chunk.text or not chunk.text.strip() for chunk in chunks):
            raise IndexingError(
                f"document {document_id!r} has empty chunk text; refusing to index"
            )

        # Pre-flight (transient failures defer WITHOUT any transition):
        # providers reachable + active manifest compatible. Any failure
        # past the first transition fails the job/document instead, so
        # the deferral boundary is exactly here.
        self._preflight_available()
        manifest = self.ensure_active_index()
        if manifest.vector_dimension is None:
            raise IndexingError(
                f"active index {manifest.index_version!r} has no recorded vector "
                "dimension; run a rebuild to repair the manifest"
            )
        dimension = manifest.vector_dimension
        heartbeat = self._heartbeat(job_id, worker_id)

        self._advance(
            job_id, document_id, IngestionJobStatus.EMBEDDING, DocumentStatus.EMBEDDING
        )
        heartbeat()

        vectors: list[list[float]] = []
        batch_size = self._settings.embedding_batch_size
        for start in range(0, len(chunks), batch_size):
            heartbeat()
            # Phase 7A cooperative backpressure: never start a new
            # embedding batch while a foreground generation holds an
            # interactive lease. An already-started batch always
            # finishes (bounded provider call above the checkpoint).
            self._wait_for_background_slot(job_id, worker_id)
            batch = chunks[start : start + batch_size]
            embed_started = time.perf_counter()
            vectors.extend(
                self._embed_texts(
                    [chunk.text for chunk in batch], expected_dimension=dimension
                )
            )
            if self._metrics is not None:
                self._metrics.record_timing(
                    "embedding_batch",
                    (time.perf_counter() - embed_started) * 1000,
                )

        self._advance(
            job_id, document_id, IngestionJobStatus.INDEXING, DocumentStatus.INDEXING
        )
        heartbeat()

        upsert_size = self._settings.qdrant_upsert_batch_size
        points = [
            VectorPoint(
                id=point_id_for(chunk.id, manifest.index_version),
                vector=vector,
                payload=build_point_payload(
                    chunk,
                    embedding_model=manifest.embedding_model,
                    index_version=manifest.index_version,
                ),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(points), upsert_size):
            heartbeat()
            self._upsert(manifest.collection_name, points[start : start + upsert_size])

        try:
            found = self._vector_index.count_points(
                manifest.collection_name,
                document_id=document_id,
                index_version=manifest.index_version,
            )
        except (EmbeddingProviderError, QdrantError) as exc:
            raise IndexingError(
                f"post-upsert verification count failed: {exc}"
            ) from exc
        if found != len(chunks):
            raise IndexingError(
                f"verification failed for document {document_id!r}: expected "
                f"{len(chunks)} points in {manifest.collection_name!r} "
                f"(index {manifest.index_version!r}), found {found}; "
                "document NOT marked ready — retry indexing"
            )
        heartbeat()
        self._documents.complete_indexing(
            document_id,
            embedding_model=manifest.embedding_model,
            index_version=manifest.index_version,
        )
        self._jobs.transition_job(job_id, IngestionJobStatus.SUCCEEDED)
        logger.info(
            "document %s indexed and ready (%s points, index %s)",
            document_id,
            found,
            manifest.index_version,
        )

    def _preflight_available(self) -> None:
        """Transient-outage gate run before any state transition."""
        try:
            embedder_up = self._embedder.is_available()  # type: ignore[attr-defined]
        except AttributeError:
            embedder_up = True
        except Exception as exc:  # provider probe raised unexpectedly
            if _is_transient(exc):
                raise IndexUnavailableError(
                    f"embedding provider unavailable: {exc}"
                ) from exc
            raise IndexingError(f"embedding provider probe failed: {exc}") from exc
        if not embedder_up:
            raise IndexUnavailableError(
                "embedding provider (embedded bundle) is unavailable; indexing deferred "
                "until it responds (document stays awaiting_indexing)"
            )
        try:
            qdrant_up = self._vector_index.is_available()
        except (EmbeddingProviderError, QdrantError) as exc:
            if _is_transient(exc):
                raise IndexUnavailableError(f"Qdrant unavailable: {exc}") from exc
            raise IndexingError(f"Qdrant probe failed: {exc}") from exc
        if not qdrant_up:
            raise IndexUnavailableError(
                "Qdrant is unavailable; indexing deferred until it responds "
                "(document stays awaiting_indexing)"
            )

    def _wait_for_background_slot(self, job_id: str, worker_id: str) -> None:
        """Block (polling) while foreground generation owns the runtime.

        While waiting the job/document stay in ``embedding`` and the
        job lease is heartbeated, so the job cannot be stolen. Raises
        :class:`LeaseLostError` if the job lease is lost while waiting.
        No-op when no gate is configured (sequential defaults).
        """
        gate = self._background_gate
        if gate is None:
            return
        heartbeat = self._heartbeat(job_id, worker_id)
        started = time.monotonic()
        deferred = False
        while gate.background_deferred():
            deferred = True
            heartbeat()
            time.sleep(self._settings.background_poll_interval_seconds)
        if deferred and self._metrics is not None:
            self._metrics.record_deferral(time.monotonic() - started)

    def _heartbeat(self, job_id: str, worker_id: str) -> Callable[[], None]:
        def _beat() -> None:
            renewed = self._jobs.heartbeat_job(
                job_id,
                worker_id=worker_id,
                lease_seconds=self._settings.indexing_lease_seconds,
            )
            if not renewed:
                raise LeaseLostError(
                    f"worker {worker_id!r} no longer owns job {job_id!r}"
                )

        return _beat

    def _advance(
        self,
        job_id: str,
        document_id: str,
        job_target: IngestionJobStatus,
        document_target: DocumentStatus,
    ) -> None:
        self._documents.transition_status(document_id, document_target)
        self._jobs.transition_job(job_id, job_target)

    # -- rebuild -----------------------------------------------------------------------

    def rebuild_index(self) -> dict[str, Any]:
        """Re-embed all ready documents into a staging collection and switch.

        Maintenance mode pauses indexing claims for the duration. The
        active collection is never overwritten; on any failure before
        the alias switch the previous active index keeps serving.
        See the module docstring / phase spec for recovery boundaries.
        """
        active = self._manifests.get_active()
        if active is None:
            raise RebuildRefusedError(
                "no active index manifest exists; run initial activation first "
                "(python -m ragbot.index_admin activate)"
            )
        # Probe + compatibility BEFORE touching maintenance mode, so a
        # refused rebuild leaves workers running against the old index.
        dimension = self.probe_dimension()
        components = self._components(dimension=dimension)
        stored = active.metadata.get("components")
        if not isinstance(stored, Mapping):
            raise RebuildRefusedError(
                f"active index {active.index_version!r} has no recorded fingerprint "
                "components; cannot prove a rebuild is safe — repair/recreate "
                "the index explicitly"
            )
        stored_rechunk = {key: stored.get(key) for key in _RECHUNK_KEYS}
        if stored_rechunk != components.rechunk_dict():
            raise RebuildRefusedError(
                "configuration change requires re-chunking, not just re-embedding "
                f"(changed: {sorted(k for k in _RECHUNK_KEYS if stored_rechunk.get(k) != components.rechunk_dict().get(k))}). "
                "Rebuild only re-embeds existing chunks; re-import the "
                "documents so they are re-parsed/re-chunked under the new "
                "configuration, then rebuild"
            )
        index_version = index_version_for(components)
        if index_version == active.index_version:
            raise RebuildRefusedError(
                "current configuration already matches the active index "
                f"{active.index_version!r}; nothing to rebuild"
            )
        collection_name = collection_name_for(index_version)
        # Maintenance ON before the snapshot: workers stop claiming, so
        # the ready set (and its chunks) cannot change under the build.
        self.set_maintenance(True)
        alias_switched = False
        manifest: IndexManifestRecord | None = None
        try:
            ready_docs = self._list_all_ready()
            self._check_chunks_rebuildable(ready_docs)
            self._ensure_collection(collection_name, dimension)
            manifest = self._get_or_create_manifest(
                index_version=index_version,
                components=components,
                collection_name=collection_name,
                metadata={
                    "components": components.to_dict(),
                    "alias": self._settings.qdrant_collection_alias,
                    "distance": DISTANCE,
                    "payload_schema": PAYLOAD_SCHEMA_VERSION,
                },
            )
            if manifest.status is IndexManifestStatus.ACTIVE:
                raise RebuildRefusedError(
                    f"manifest {index_version!r} is already active; refusing"
                )

            expected_per_doc: dict[str, int] = {}
            for document in ready_docs:
                chunks = self._documents.list_chunks(document.id)
                expected_per_doc[document.id] = len(chunks)
                self._embed_and_upsert(
                    collection_name,
                    chunks,
                    embedding_model=components.embedding_model,
                    index_version=index_version,
                    dimension=dimension,
                )
            expected_total = sum(expected_per_doc.values())
            self._validate_staging(
                collection_name,
                expected_per_doc,
                expected_total,
                index_version=index_version,
            )
            self._manifests.update_counts(
                manifest.id,
                document_count=len(expected_per_doc),
                vector_count=expected_total,
            )
            metadata = dict(manifest.metadata)
            metadata["validation"] = {
                "validated_at": utc_now_iso(),
                "expected_documents": len(expected_per_doc),
                "expected_vectors": expected_total,
                "method": "exact total + per-document counts in staging collection",
            }
            metadata["activation_pending"] = {
                "from_index_version": active.index_version,
                "from_embedding_model": active.embedding_model,
            }
            manifest = self._manifests.set_metadata(manifest.id, metadata)

            self._vector_index.set_alias(
                self._settings.qdrant_collection_alias, collection_name
            )
            alias_switched = True
            self._manifests.activate_manifest(manifest.id)
            self._documents.restamp_index_metadata(
                from_index_version=active.index_version,
                embedding_model=components.embedding_model,
                index_version=index_version,
            )
            current = self._manifests.get_manifest(manifest.id)
            if current is not None:
                cleaned = {
                    key: value
                    for key, value in current.metadata.items()
                    if key != "activation_pending"
                }
                self._manifests.set_metadata(manifest.id, cleaned)
            self.set_maintenance(False)
            logger.info(
                "rebuild complete: %s -> %s (%s vectors, %s documents); "
                "previous collection %s retained",
                active.index_version,
                index_version,
                expected_total,
                len(expected_per_doc),
                active.collection_name,
            )
            return {
                "from_index_version": active.index_version,
                "to_index_version": index_version,
                "collection_name": collection_name,
                "documents": len(expected_per_doc),
                "vectors": expected_total,
                "previous_collection_retained": active.collection_name,
            }
        except Exception as exc:
            if not alias_switched and manifest is not None:
                try:
                    self._manifests.mark_failed(
                        manifest.id, f"{type(exc).__name__}: {exc}"
                    )
                except Exception:  # manifest may have moved on; best effort
                    logger.debug(
                        "could not mark staging manifest failed", exc_info=True
                    )
            raise
        finally:
            if not alias_switched:
                # Pre-switch failure: the old active index still serves.
                self.set_maintenance(False)
            # Post-switch failure: maintenance stays ON; reconciliation
            # (worker startup / ensure_active_index) finishes activation.

    def _list_all_ready(self) -> list[Any]:
        ready: list[Any] = []
        offset = 0
        page = 500
        while True:
            batch = self._documents.list_documents(
                status=DocumentStatus.READY, limit=page, offset=offset
            )
            ready.extend(batch)
            if len(batch) < page:
                return ready
            offset += page

    def _check_chunks_rebuildable(self, ready_docs: Sequence[Any]) -> None:
        """Refuse when persisted chunks predate the current chunker/parsers."""
        for document in ready_docs:
            for chunk in self._documents.list_chunks(document.id):
                if chunk.chunker_version != CHUNKER_VERSION:
                    raise RebuildRefusedError(
                        f"document {document.id!r} has chunks from chunker "
                        f"{chunk.chunker_version!r}, current is "
                        f"{CHUNKER_VERSION!r}; re-chunking is required, which a "
                        "re-embedding rebuild cannot do — re-import the document"
                    )
                if chunk.parser_version not in KNOWN_PARSER_VERSIONS:
                    raise RebuildRefusedError(
                        f"document {document.id!r} has chunks from parser "
                        f"{chunk.parser_version!r}, which is not a current parser "
                        f"({', '.join(KNOWN_PARSER_VERSIONS)}); re-import the document"
                    )

    def _embed_and_upsert(
        self,
        collection_name: str,
        chunks: Sequence[ChunkRecord],
        *,
        embedding_model: str,
        index_version: str,
        dimension: int,
    ) -> None:
        batch_size = self._settings.embedding_batch_size
        upsert_size = self._settings.qdrant_upsert_batch_size
        pending: list[VectorPoint] = []
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors = self._embed_texts(
                [chunk.text for chunk in batch], expected_dimension=dimension
            )
            for chunk, vector in zip(batch, vectors, strict=True):
                pending.append(
                    VectorPoint(
                        id=point_id_for(chunk.id, index_version),
                        vector=vector,
                        payload=build_point_payload(
                            chunk,
                            embedding_model=embedding_model,
                            index_version=index_version,
                        ),
                    )
                )
                if len(pending) >= upsert_size:
                    self._upsert(collection_name, pending)
                    pending = []
        if pending:
            self._upsert(collection_name, pending)

    def _validate_staging(
        self,
        collection_name: str,
        expected_per_doc: Mapping[str, int],
        expected_total: int,
        *,
        index_version: str,
    ) -> None:
        try:
            info = self._vector_index.collection_info(collection_name)
            if info is None:
                raise IndexingError(
                    f"staging collection {collection_name!r} vanished before validation"
                )
            if info.points_count != expected_total:
                raise IndexingError(
                    f"staging validation failed: expected {expected_total} points "
                    f"in {collection_name!r}, found {info.points_count}; "
                    "refusing to activate (leftover points from an abandoned "
                    "build? remove the staging collection explicitly and retry)"
                )
            for document_id, expected in expected_per_doc.items():
                found = self._vector_index.count_points(
                    collection_name,
                    document_id=document_id,
                    index_version=index_version,
                )
                if found != expected:
                    raise IndexingError(
                        f"staging validation failed for document {document_id!r}: "
                        f"expected {expected} points, found {found}"
                    )
        except (EmbeddingProviderError, QdrantError) as exc:
            raise IndexingError(
                f"staging validation could not complete: {exc}"
            ) from exc

    # -- operational status ------------------------------------------------------------

    def index_status(self) -> dict[str, Any]:
        """Assemble the operational index view (no reconciliation writes)."""
        active = self._manifests.get_active()
        qdrant_reachable = False
        alias_target: str | None = None
        active_points: int | None = None
        try:
            qdrant_reachable = self._vector_index.is_available()
        except Exception:  # noqa: BLE001 - status endpoint must never 500 on a probe
            qdrant_reachable = False
        if qdrant_reachable:
            try:
                alias_target = self._vector_index.alias_target(
                    self._settings.qdrant_collection_alias
                )
            except (EmbeddingProviderError, QdrantError):
                alias_target = None
        config_matches: bool | None = None
        if active is not None:
            stored = active.metadata.get("components")
            if isinstance(stored, Mapping):
                now = self._components(dimension=active.vector_dimension).to_dict(
                    include_dimension=False
                )
                stored_sans = {
                    key: value for key, value in stored.items() if key != "dimension"
                }
                config_matches = now == stored_sans
            if qdrant_reachable:
                try:
                    info = self._vector_index.collection_info(active.collection_name)
                    active_points = info.points_count if info is not None else None
                except (EmbeddingProviderError, QdrantError):
                    active_points = None
        pending_activation = False
        if alias_target is not None:
            pending_activation = any(
                manifest.collection_name == alias_target
                for manifest in self._manifests.list_manifests(
                    status=IndexManifestStatus.BUILDING
                )
            )
        return {
            "active": (
                {
                    "index_version": active.index_version,
                    "collection_name": active.collection_name,
                    "alias": active.metadata.get(
                        "alias", self._settings.qdrant_collection_alias
                    ),
                    "embedding_model": active.embedding_model,
                    "vector_dimension": active.vector_dimension,
                    "document_count": active.document_count,
                    "vector_count": active.vector_count,
                    "activated_at": active.activated_at,
                }
                if active is not None
                else None
            ),
            "configured_embedding_model": getattr(self._embedder, "model_id", None)
            or bundle_embedding_identity(self._settings.resolved_runtime_bundle_dir)[0]
            or "unconfigured",
            "config_matches": config_matches,
            "rebuild_required": config_matches is False,
            "maintenance_mode": self.maintenance_enabled(),
            "alias_target": alias_target,
            "pending_activation": pending_activation,
            "qdrant_reachable": qdrant_reachable,
            "ready_documents": self._documents.count_documents(
                status=DocumentStatus.READY
            ),
            "awaiting_documents": self._documents.count_documents(
                status=DocumentStatus.AWAITING_INDEXING
            ),
            "active_index_chunks": (
                self._documents.count_chunks(index_version=active.index_version)
                if active is not None
                else 0
            ),
            "active_index_points": active_points,
        }

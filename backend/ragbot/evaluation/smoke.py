"""Deterministic synthetic smoke fixture (Phase 5A).

Builds a tiny four-document corpus in disposable temporary storage
through the *real* import/chunk/index code paths, backed by
in-memory fake providers (token-hash embedder + cosine index —
defined here so the CLI works without the test suite).

**Synthetic only.** This fixture exercises harness mechanics
(loading, scoping, metrics, reporting). It is not evidence about
real research-RAG quality and must never be quoted as such.

Reproducibility: the builder temporarily substitutes deterministic,
counter-based UUID generation while importing/chunking/indexing so
document/chunk ids — and therefore the dataset content hash — are
byte-identical across runs. Production code is otherwise unchanged;
the substitution is restored before returning, and the fixture's
database lives under a caller-provided temporary root.

Corpus construction guarantees: every distinguishing gold sentence
appears exactly once, so gold/acceptable chunk assignment is
unambiguous by construction (the builder fails loudly otherwise).
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.evaluation.dataset import EvalDataset, parse_dataset
from ragbot.evaluation.runner import canonical_dataset_hash
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.ingestion.indexing import IndexingService
from ragbot.ingestion.indexing_worker import IndexingWorker
from ragbot.ingestion.worker import IngestionWorker
from ragbot.providers.base import RerankerProvider
from ragbot.providers.ollama import OllamaUnavailable
from ragbot.providers.qdrant import (
    CollectionInfo,
    QdrantError,
    ScoredPoint,
    VectorPoint,
)
from ragbot.retrieval.service import RetrievalService
from ragbot.storage.catalog import IndexManifestRepository
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.files import ContentAddressedFileStore

__all__ = [
    "SMOKE_CORPUS_ID",
    "SmokeEmbedder",
    "SmokeFixture",
    "SmokeReranker",
    "SmokeVectorIndex",
    "build_smoke_fixture",
    "smoke_documents",
]

SMOKE_CORPUS_ID = "smoke-fixture-v1"
SMOKE_EMBED_MODEL = "smoke-fake-embed"
SMOKE_DIMENSION = 48

_TOKEN_RE = re.compile(r"\w+")


# ---------------------------------------------------------------------------
# In-memory fake providers (fixture-local, deterministic)
# ---------------------------------------------------------------------------


class SmokeEmbedder:
    """Token-hash embedder: shared vocabulary => related vectors."""

    provider_name = "smoke-fake-embedder"
    input_serialization = "verbatim-text-v1"
    normalization = "none-provider-returned-v1"

    def __init__(
        self,
        model: str = SMOKE_EMBED_MODEL,
        dimension: int = SMOKE_DIMENSION,
        *,
        available: bool = True,
    ) -> None:
        self.model = model
        self.dimension = dimension
        self.available = available

    def is_available(self) -> bool:
        return self.available

    def embed(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> list[list[float]]:
        if not self.available:
            raise OllamaUnavailable("smoke fake embedder is unavailable")
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in _TOKEN_RE.findall(text.lower()):
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            vector[int(digest[:8], 16) % self.dimension] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class SmokeVectorIndex:
    """In-memory VectorIndexProvider double with cosine search."""

    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self._collections: dict[str, dict[str, Any]] = {}
        self._aliases: dict[str, str] = {}

    def is_available(self) -> bool:
        return self.available

    def _resolve(self, name: str) -> str:
        return self._aliases.get(name, name)

    def collection_info(self, collection_name: str) -> CollectionInfo | None:
        entry = self._collections.get(collection_name)
        if entry is None:
            return None
        return CollectionInfo(
            name=collection_name,
            points_count=len(entry["points"]),
            vector_dimension=entry["dimension"],
            distance=entry["distance"],
            payload_indexed_fields=tuple(sorted(entry["payload_indexes"])),
        )

    def create_collection(
        self, collection_name: str, *, dimension: int, distance: str = "cosine"
    ) -> None:
        if collection_name in self._collections:
            raise QdrantError(
                f"collection {collection_name!r} already exists", status=409
            )
        self._collections[collection_name] = {
            "dimension": dimension,
            "distance": distance,
            "points": {},
            "payload_indexes": set(),
        }

    def ensure_payload_indexes(
        self, collection_name: str, fields: Mapping[str, str]
    ) -> None:
        entry = self._collections[self._resolve(collection_name)]
        entry["payload_indexes"].update(fields)

    def upsert_points(
        self, collection_name: str, points: Sequence[VectorPoint], *, wait: bool = True
    ) -> None:
        entry = self._collections[self._resolve(collection_name)]
        for point in points:
            entry["points"][point.id] = point

    def count_points(
        self,
        collection_name: str,
        *,
        document_id: str | None = None,
        index_version: str | None = None,
    ) -> int:
        entry = self._collections.get(self._resolve(collection_name))
        if entry is None:
            return 0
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
        limit: int,
        document_ids: Sequence[str] | None = None,
        origin: str | None = None,
    ) -> list[ScoredPoint]:
        target = self._resolve(collection_name)
        entry = self._collections.get(target)
        if entry is None:
            raise QdrantError(f"collection {collection_name!r} not found", status=404)
        query = [float(value) for value in vector]
        query_norm = math.sqrt(sum(value * value for value in query)) or 1.0
        scored: list[ScoredPoint] = []
        for point in entry["points"].values():
            if document_ids and point.payload.get("document_id") not in document_ids:
                continue
            if origin is not None and point.payload.get("origin") != origin:
                continue
            values = [float(value) for value in point.vector]
            point_norm = math.sqrt(sum(value * value for value in values)) or 1.0
            similarity = sum(q * v for q, v in zip(query, values, strict=True)) / (
                query_norm * point_norm
            )
            scored.append(
                ScoredPoint(id=point.id, score=similarity, payload=point.payload)
            )
        scored.sort(key=lambda hit: (-hit.score, hit.id))
        return scored[:limit]

    def list_aliases(self) -> dict[str, str]:
        return dict(self._aliases)

    def alias_target(self, alias_name: str) -> str | None:
        return self._aliases.get(alias_name)

    def set_alias(self, alias_name: str, collection_name: str) -> None:
        self._aliases[alias_name] = collection_name

    def delete_collection(self, collection_name: str) -> None:
        self._collections.pop(collection_name, None)


class SmokeReranker:
    """Deterministic fake cross-encoder for A/B smoke runs (Phase 5B).

    Scores by query-token overlap normalised by text length. This
    is a *fake* stand-in for harness mechanics (ordering changes,
    diagnostics, fallback paths) — it is not a cross-encoder and
    its A/B deltas say nothing about real reranking quality.
    """

    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self.calls: list[tuple[str, list[str]]] = []

    def is_available(self) -> bool:
        return self.available

    def availability_error(self) -> str | None:
        return None if self.available else "smoke reranker marked unavailable"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        query_tokens = set(_TOKEN_RE.findall(query.lower()))
        scores: list[float] = []
        for text in texts:
            tokens = _TOKEN_RE.findall(text.lower())
            overlap = len(query_tokens & set(tokens))
            scores.append(overlap / math.sqrt(max(1, len(tokens))))
        return scores


# ---------------------------------------------------------------------------
# Corpus content: unique lead sentences + deterministic topic filler.
# Distinguishing tokens appear in exactly one lead sentence per document.
# ---------------------------------------------------------------------------


def _filler_sentences(parts: list[str], tasks: list[str], count: int) -> list[str]:
    templates = [
        "Crew note {n}: the {part} was checked during {task} rounds along the service walkway",
        "Log entry {n}: the {part} condition matched the seasonal checklist after {task}",
        "Report {n}: during {task} the {part} showed normal wear for this stage of the season",
        "Diary {n}: routine {task} left the {part} clean tagged and ready for the next visit",
    ]
    sentences: list[str] = []
    for i in range(count):
        template = templates[i % len(templates)]
        sentences.append(
            template.format(
                n=i + 1,
                part=parts[i % len(parts)],
                task=tasks[(i // len(parts)) % len(tasks)],
            )
        )
    return sentences


def _doc_text(leads: list[str], parts: list[str], tasks: list[str]) -> str:
    filler = _filler_sentences(parts, tasks, 28)
    sentences = (
        leads[0:3]
        + filler[0:8]
        + leads[3:5]
        + filler[8:16]
        + leads[5:7]
        + filler[16:24]
        + leads[7:8]
        + filler[24:28]
    )
    paragraphs: list[str] = []
    for start in range(0, len(sentences), 5):
        chunk = sentences[start : start + 5]
        paragraphs.append(". ".join(chunk) + ".")
    return "\n\n".join(paragraphs) + "\n"


_TURBINE_LEADS = [
    "Coastal wind turbines stand above the harbor approach where service boats wait for calm dawns",
    "The anemometer mast beside each turbine measures rotor speed before pitch control adjusts blade angle",
    "Blade pitch bearings receive grease matched to salt fog exposure during winter storm cycles",
    "A zephyrquill marker flags the calibrated vane handled carefully during coast inspections",
    "The gearbox oil sampler draws warm lubricant from the nacelle sump for laboratory particle counts",
    "Harbor maintenance crews record timber access dates when service vessels cannot reach the platform",
    "Technicians torque foundation bolts after the first gale season settles the transition piece",
    "Spare blade root bolts rest in sealed containers inside the harbor spare parts store",
]
_COFFEE_LEADS = [
    "The small espresso bar opens before sunrise beside the market hall shutter doors",
    "Espresso extraction improves when water reaches 93 degrees so the puck releases evenly",
    "Brew pressure near nine bar keeps the shot flowing steadily through the coffee bed",
    "Grinder burrs produce uniform particles that prevent channeling water around dry pockets",
    "Fresh beans rest after roasting so trapped carbon dioxide escapes before brewing begins",
    "The tamper compresses grounds level when the barista keeps the portafilter steady",
    "A rinse of the brew head removes stale oils that would flatten the crema aroma",
    "Steamed milk develops a glossy microfoam when the wand stays just below the surface",
]
_BEE_LEADS = [
    "Beehives line the orchard fence where spring blossom feeds the first returning foragers",
    "The smoker bellows puff cool smoke that masks alarm pheromones while the beekeeper opens the hive",
    "Workers seal cracks with propolis resin gathered from buds along the fence line",
    "Frames lifted from the brood box reveal capped honey arcs above clusters of striped bees",
    "A queen excluder keeps the egg laying mother below the supers where honey is stored",
    "Beeswax foundation guides straight comb construction when spring colonies expand rapidly",
    "Varroa monitoring boards track mite drop counts beneath the screened bottom board",
    "Winter cluster bees consume stored honey through the coldest weeks before first flights",
]
_TIDES_LEADS = [
    "Fishing boats read the tide staff before dawn departure from the stone quay",
    "Harmonic constituents describe each tide as a sum of moon and sun rhythms with steady periods",
    "The harbor ledger records timber deliveries beside high water marks copied from the gauge board",
    "A tide clock face shows six hours for the common semi-diurnal cycle in fishing harbors",
    "Storm surge charts combine wind setup with astronomical predictions during autumn gales",
    "Moon phase springs produce the largest ranges when sun and moon align along one line",
    "Chart datum sits below the lowest astronomical tide so drying heights stay safely positive",
    "Harbor pilots note the ebb stream direction before guiding loaded barges over the bar",
]


def smoke_documents() -> dict[str, str]:
    """Topic key -> document text for the smoke corpus."""
    return {
        "turbines": _doc_text(
            _TURBINE_LEADS,
            [
                "nacelle cooler",
                "yaw brake",
                "converter cabinet",
                "hydraulic pump",
                "deck crane",
                "mooring bollard",
                "cable float",
                "substation fence",
            ],
            ["inspection", "lubrication", "torque checks", "cleaning", "photography"],
        ),
        "coffee": _doc_text(
            _COFFEE_LEADS,
            [
                "grinder hopper",
                "portafilter basket",
                "steam wand",
                "drip tray",
                "water filter",
                "bean scoop",
                "milk pitcher",
                "cup warmer",
            ],
            ["backflushing", "descaling", "calibration", "cleaning", "restocking"],
        ),
        "bees": _doc_text(
            _BEE_LEADS,
            [
                "hive stand",
                "smoker fuel tin",
                "frame lifter",
                "queen cage",
                "honey extractor",
                "veil",
                "beetle trap",
                "feeder jar",
            ],
            ["inspection", "feeding", "mite counting", "super removal", "weighing"],
        ),
        "tides": _doc_text(
            _TIDES_LEADS,
            [
                "gauge board",
                "tide staff",
                "mooring chain",
                "harbor crane",
                "signal mast",
                "drying bank",
                "sluice gate",
                "beacon ladder",
            ],
            ["cleaning", "painting", "surveying", "sounding", "photography"],
        ),
    }


# ---------------------------------------------------------------------------
# Fixture build
# ---------------------------------------------------------------------------


@dataclass
class SmokeFixture:
    root: Path
    settings: Settings
    database: Database
    service: RetrievalService
    dataset: EvalDataset
    dataset_dict: dict[str, Any]
    content_hash: str
    document_ids: dict[str, str]
    chunk_ids: dict[str, list[str]]
    embedder: SmokeEmbedder
    vector_index: SmokeVectorIndex
    reranker: RerankerProvider | None


@contextmanager
def _deterministic_uuids() -> Iterator[None]:
    """Substitute counter-based UUID4 generation (fixture build only)."""
    original = uuid.uuid4
    counter = itertools.count(1)
    base = 1 << 120

    def fake_uuid4() -> uuid.UUID:
        return uuid.UUID(int=base + next(counter))

    uuid.uuid4 = fake_uuid4  # type: ignore[misc]
    try:
        yield
    finally:
        uuid.uuid4 = original  # type: ignore[misc]


def _find_chunk(chunks: Iterable[Any], token: str) -> str:
    needle = token.lower()
    matches = [chunk.id for chunk in chunks if needle in chunk.text.lower()]
    if len(matches) != 1:
        raise AssertionError(
            f"smoke fixture bug: expected exactly one chunk containing "
            f"{token!r}, found {len(matches)}"
        )
    return matches[0]


def build_smoke_fixture(root: str | Path, *, rerank: bool = False) -> SmokeFixture:
    """Build the smoke corpus in ``root`` and its labelled dataset."""
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        data_dir=root_path / "data",
        embed_model=SMOKE_EMBED_MODEL,
        # Smaller chunks than production defaults so the tiny corpus
        # still yields several child chunks per document.
        child_chunk_size=150,
        child_chunk_overlap=30,
        parent_target_size=450,
        reranker_enabled=rerank,
    )
    database = Database(settings.resolved_database_path)
    database.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    embedder = SmokeEmbedder(model=settings.embed_model)
    vector_index = SmokeVectorIndex()

    documents_dir = root_path / "docs"
    documents_dir.mkdir(parents=True, exist_ok=True)
    import_service = DocumentImportService(
        database, ContentAddressedFileStore(settings.resolved_files_dir)
    )
    filenames = {
        "turbines": "wind-turbines.txt",
        "coffee": "coffee-brewing.txt",
        "bees": "beekeeping.txt",
        "tides": "tides-and-harbors.txt",
    }

    with _deterministic_uuids():
        document_ids: dict[str, str] = {}
        for topic, text in smoke_documents().items():
            path = documents_dir / filenames[topic]
            path.write_text(text, encoding="utf-8")
            result = import_service.import_path(path, origin=DocumentOrigin.UPLOADED)
            document_ids[topic] = result.document.id

        ingestion_worker = IngestionWorker(database, settings)
        for _ in range(100):
            if not ingestion_worker.process_one():
                break

        indexing_worker = IndexingWorker(
            database, settings, embedder=embedder, vector_index=vector_index
        )
        for _ in range(100):
            if not indexing_worker.process_one():
                break
        IndexingService(
            database, settings, embedder, vector_index
        ).ensure_active_index()

    repository = DocumentRepository(database)
    chunk_ids: dict[str, list[str]] = {}
    chunks_by_topic: dict[str, list[Any]] = {}
    for topic, document_id in document_ids.items():
        chunks = sorted(
            repository.list_chunks(document_id), key=lambda c: (c.ordinal, c.id)
        )
        chunks_by_topic[topic] = chunks
        chunk_ids[topic] = [chunk.id for chunk in chunks]

    turbine_doc = document_ids["turbines"]
    coffee_doc = document_ids["coffee"]
    bees_doc = document_ids["bees"]
    tides_doc = document_ids["tides"]

    dataset_dict: dict[str, Any] = {
        "format_version": 1,
        "name": "smoke-suite",
        "revision": "1",
        "description": (
            "Deterministic SYNTHETIC smoke fixture for harness mechanics. "
            "Not evidence of real research-RAG quality."
        ),
        "corpus": SMOKE_CORPUS_ID,
        "methodology": (
            "Hand-labelled against the synthetic four-document fixture "
            "corpus by construction (gold chunk located by its "
            "distinguishing sentence)."
        ),
        "synthetic": True,
        "queries": [
            {
                "query_id": "q-lexical-zephyr",
                "query": "zephyrquill",
                "relevant_chunk_ids": [
                    _find_chunk(chunks_by_topic["turbines"], "zephyrquill")
                ],
                "relevant_document_ids": [],
                "category": "lexical-distinctive",
                "tags": ["smoke"],
                "notes": "Single distinctive token; lexical leg must find it.",
            },
            {
                "query_id": "q-turbine-overview",
                "query": "wind turbine blade pitch anemometer nacelle rotor",
                "relevant_chunk_ids": [
                    _find_chunk(chunks_by_topic["turbines"], "anemometer")
                ],
                "acceptable_chunk_ids": [
                    _find_chunk(chunks_by_topic["turbines"], "gearbox oil")
                ],
                "relevant_document_ids": [turbine_doc],
                "category": "single-document",
                "tags": ["smoke"],
                "notes": "Chunk gold plus a substitute chunk; document gold.",
            },
            {
                "query_id": "q-harbor-overlap",
                "query": "harbor ledger maintenance timber",
                "relevant_chunk_ids": [
                    _find_chunk(chunks_by_topic["tides"], "harbor ledger")
                ],
                "relevant_document_ids": [tides_doc],
                "category": "overlapping-candidates",
                "tags": ["smoke"],
                "notes": "Both tides and turbines documents discuss harbor maintenance.",
            },
            {
                "query_id": "q-scoped-turbine",
                "query": "harbor maintenance timber",
                "relevant_chunk_ids": [
                    _find_chunk(chunks_by_topic["turbines"], "harbor maintenance")
                ],
                "relevant_document_ids": [turbine_doc],
                "document_ids": [turbine_doc],
                "category": "scoped",
                "tags": ["smoke"],
                "notes": "Scope must be preserved exactly in both legs.",
            },
            {
                "query_id": "q-coffee-temperature",
                "query": "espresso water temperature extraction brewing",
                "relevant_chunk_ids": [
                    _find_chunk(chunks_by_topic["coffee"], "93 degrees")
                ],
                "relevant_document_ids": [coffee_doc],
                "category": "semantic",
                "tags": ["smoke"],
                "notes": "Topic vocabulary shared with several coffee chunks.",
            },
            {
                "query_id": "q-bees-smoker",
                "query": "smoker bellows cool colony inspection hive",
                "relevant_chunk_ids": [_find_chunk(chunks_by_topic["bees"], "bellows")],
                "relevant_document_ids": [bees_doc],
                "category": "semantic",
                "tags": ["smoke"],
                "notes": "Distinctive beekeeping vocabulary.",
            },
            {
                "query_id": "q-tides-document-only",
                "query": "harmonic constituents predict water level",
                "relevant_chunk_ids": [],
                "relevant_document_ids": [tides_doc],
                "category": "document-level-only",
                "tags": ["smoke"],
                "notes": "Document gold only; chunk metrics must not claim it.",
            },
            {
                "query_id": "q-no-match-diagnostic",
                "query": "quantum chromodynamics lattice",
                "relevant_chunk_ids": [],
                "relevant_document_ids": [],
                "labelled": False,
                "category": "unanswerable-diagnostic",
                "tags": ["smoke"],
                "notes": (
                    "Unlabelled diagnostic: vocabulary absent from the corpus. "
                    "Dense nearest-neighbour search may still return items; "
                    "the lexical leg should not."
                ),
            },
        ],
    }

    dataset = parse_dataset(dataset_dict)
    active = IndexManifestRepository(database).get_active()
    if active is None:  # pragma: no cover - fixture invariant
        raise AssertionError("smoke fixture bug: no active index after build")

    reranker: RerankerProvider | None = SmokeReranker() if rerank else None
    return SmokeFixture(
        root=root_path,
        settings=settings,
        database=database,
        service=RetrievalService(
            database,
            settings,
            embedder,
            vector_index,
            reranker=reranker,
        ),
        embedder=embedder,
        vector_index=vector_index,
        reranker=reranker,
        dataset=dataset,
        dataset_dict=dataset_dict,
        content_hash=canonical_dataset_hash(dataset_dict),
        document_ids=document_ids,
        chunk_ids=chunk_ids,
    )

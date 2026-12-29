"""Phase 6B multi-paper synthesis tests.

Fake generation providers + temporary SQLite only (the Phase 6A
fixture pattern: real import/index workers with fake embedder and
vector index, real 6A evidence service for happy paths, scripted
evidence bundles for deterministic edge cases). No real models,
no Qdrant, no GPU. Synthetic fixtures exercise orchestration
machinery only — no retrieval/generation quality claims.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

from ragbot.config import Settings
from ragbot.documents import DocumentOrigin
from ragbot.generation.multi_paper import (
    MultiPaperGenerationService,
    PreparedMultiPaper,
)
from ragbot.generation.multi_paper_prompts import NotesParseError, parse_notes
from ragbot.generation.service import (
    GenerationBusy,
    GenerationService,
    RequestInProgress,
    StreamCancelled,
    StreamToken,
)
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.ingestion.indexing_worker import IndexingWorker
from ragbot.ingestion.worker import IngestionWorker
from ragbot.main import create_app
from ragbot.providers.base import GenerationChunk
from ragbot.reasoning.evidence import (
    CollectionResponse,
    CoverageSummary,
    DeferredEntry,
    EvidenceCollectionError,
    EvidenceEntry,
    FacetCoverage,
    MultiPaperEvidenceService,
    PaperEvidence,
)
from ragbot.retrieval.service import RetrievalService
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.files import ContentAddressedFileStore
from ragbot.storage.generation import GenerationRequestRepository
from ragbot.storage.states import GenerationRequestStatus
from tests.unit.fakes import FakeEmbedder, FakeGenerationProvider, FakeVectorIndex


def _body(term: str, sections: int = 24) -> str:
    parts = []
    for i in range(sections):
        parts.append(
            f"## Section {i}\nThe {term} mechanism {i} shows distinctive "
            "calibration behaviour under repeated synthetic measurement "
            f"conditions in paragraph block {i} with supporting detail."
        )
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Scripted generation fake (prompt-dispatching)
# ---------------------------------------------------------------------------


def default_notes_handler(prompt: str) -> str:
    """Build valid notes from the papers/labels present in the prompt."""
    blocks: list[str] = []
    for section in re.split(r"\nPaper doc_", prompt)[1:]:
        doc_id = section.split()[0]
        allocated = re.findall(r"\[Evidence (E\d+)\]", section)
        deferred = re.findall(r"\[Chunk ([0-9a-fA-F-]+)\]", section)
        if allocated:
            evidence_field = ", ".join(f"[{label}]" for label in allocated)
        elif deferred:
            evidence_field = ", ".join(deferred)
        else:  # pragma: no cover - prompt construction guarantees one
            evidence_field = "none"
        blocks.append(
            f"PAPER doc_{doc_id}\n"
            "status: evidence_found\n"
            f"method: synthetic method for doc_{doc_id}\n"
            f"dataset: synthetic dataset for doc_{doc_id}\n"
            f"findings: synthetic findings for doc_{doc_id}\n"
            "limitations: synthetic limitation\n"
            f"evidence: {evidence_field}\n"
            "missing: synthetic missing item"
        )
    return "\n\n".join(blocks)


class ScriptedModel:
    """GenerationProvider fake dispatching on prompt kind."""

    model_id = "fake-qwen:2b"

    def __init__(
        self,
        *,
        notes_handler: Any = None,
        synthesis_script: list[Any] | None = None,
        notes_gate: threading.Event | None = None,
        synthesis_gate: threading.Event | None = None,
        notes_info: dict[str, Any] | None = None,
    ) -> None:
        self.notes_handler = notes_handler or default_notes_handler
        self.synthesis_script: list[Any] = (
            synthesis_script
            if synthesis_script is not None
            else ["Synthesis agrees across papers [E1]."]
        )
        self.notes_gate = notes_gate
        self.synthesis_gate = synthesis_gate
        self.notes_info = notes_info or {}
        self.notes_prompts: list[str] = []
        self.synthesis_prompts: list[str] = []
        self.notes_calls = 0
        self.synthesis_calls = 0

    def generate(self, prompt: str) -> str:
        raise AssertionError("6B orchestration must use generate_stream")

    def generate_stream(self, prompt: str):  # type: ignore[no-untyped-def]
        if "extract structured evidence notes" in prompt or (
            "supplementary evidence notes" in prompt
        ):
            self.notes_calls += 1
            self.notes_prompts.append(prompt)
            if self.notes_gate is not None:
                self.notes_gate.wait(timeout=10)
            outcome = self.notes_handler(prompt)
            if isinstance(outcome, BaseException):
                raise outcome
            mid = max(1, len(outcome) // 2)
            yield GenerationChunk(text=outcome[:mid])
            yield GenerationChunk(text=outcome[mid:])
            yield GenerationChunk(text="", done=True, info=dict(self.notes_info))
            return
        self.synthesis_calls += 1
        self.synthesis_prompts.append(prompt)
        for index, item in enumerate(self.synthesis_script):
            if isinstance(item, BaseException):
                raise item
            if index == 1 and self.synthesis_gate is not None:
                self.synthesis_gate.wait(timeout=10)
            yield GenerationChunk(text=item)
        yield GenerationChunk(text="", done=True, info={"eval_count": 3})


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_EMBED_MODEL": "fake-embed",
            "RAG_LLM_MODEL": "fake-qwen:2b",
        }
    )


@pytest.fixture()
def env(tmp_path: Path, settings: Settings):  # type: ignore[no-untyped-def]
    app = create_app(settings)
    embedder = FakeEmbedder(dimension=4)
    vector_index = FakeVectorIndex()
    slots = threading.BoundedSemaphore(settings.generation_slots)
    cancel_events: dict[str, threading.Event] = {}
    cancel_lock = threading.Lock()
    with TestClient(app) as client:
        database: Database = app.state.database
        incoming = tmp_path / "incoming"
        incoming.mkdir(exist_ok=True)

        def import_paper(name: str, term: str) -> str:
            path = incoming / name
            path.write_text(_body(term), encoding="utf-8")
            importer = DocumentImportService(
                database, ContentAddressedFileStore(settings.resolved_files_dir)
            )
            result = importer.import_path(path, origin=DocumentOrigin.UPLOADED)
            IngestionWorker(database, settings).run_until_idle()
            IndexingWorker(
                database, settings, embedder=embedder, vector_index=vector_index
            ).run_until_idle()
            return result.document.id

        alpha = import_paper("alpha.txt", "zephyrquill")
        beta = import_paper("beta.txt", "quixotically")
        gamma = import_paper("gamma.txt", "woozle")
        retrieval = RetrievalService(database, settings, embedder, vector_index)
        evidence = MultiPaperEvidenceService(database, settings, retrieval)
        base_generator = FakeGenerationProvider(["single-paper answer [E1]"])
        generation = GenerationService(
            database,
            settings,
            retrieval,
            base_generator,
            slots=slots,
            cancel_events=cancel_events,
            cancel_lock=cancel_lock,
        )
        app.state.retrieval_service = retrieval
        app.state.generation_service = generation
        namespace = SimpleNamespace(
            app=app,
            client=client,
            database=database,
            settings=settings,
            retrieval=retrieval,
            evidence=evidence,
            generation=generation,
            base_generator=base_generator,
            slots=slots,
            cancel_events=cancel_events,
            cancel_lock=cancel_lock,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
        _install_mp(namespace, ScriptedModel())
        yield namespace


def _install_mp(
    env: Any,
    model: Any,
    *,
    settings: Settings | None = None,
    evidence: Any = None,
) -> MultiPaperGenerationService:
    service = MultiPaperGenerationService(
        env.database,
        settings if settings is not None else env.settings,
        env.retrieval,
        model,
        evidence if evidence is not None else env.evidence,
        slots=env.slots,
        cancel_events=env.cancel_events,
        cancel_lock=env.cancel_lock,
    )
    env.app.state.multi_paper_generation_service = service
    env.mp = service
    env.model = model
    return service


class StubEvidence:
    def __init__(self, bundle: Any = None, exc: BaseException | None = None) -> None:
        self.bundle = bundle
        self.exc = exc
        self.calls = 0

    def collect(self, request: Any) -> CollectionResponse:
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        return self.bundle


def _chunk_ids(env: Any, document_id: str) -> list[str]:
    return [c.id for c in DocumentRepository(env.database).list_chunks(document_id)]


def _chat(client: TestClient) -> str:
    response = client.post("/api/v1/chats", json={"title": "MP"})
    assert response.status_code == 201
    return response.json()["id"]


def _parse_sse(lines: list[str]) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    current: str | None = None
    for line in lines:
        if line.startswith("event: "):
            current = line[len("event: ") :]
        elif line.startswith("data: ") and current is not None:
            import json

            events.append((current, json.loads(line[len("data: ") :])))
            current = None
    return events


def _answer(
    env: Any, chat_id: str, *, client_request_id: str = "mp-1", **overrides: Any
) -> tuple[int, list[tuple[str, dict[str, Any]]], Any]:
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "query": "calibration",
        "document_ids": [env.alpha, env.beta],
        "client_request_id": client_request_id,
    }
    payload.update(overrides)
    with env.client.stream(
        "POST", "/api/v1/reasoning/answer", json=payload
    ) as response:
        if response.status_code != 200:
            import json

            return response.status_code, [], json.loads(response.read())
        lines = list(response.iter_lines())
    return 200, _parse_sse(lines), None


def _request_row(env: Any, request_id: str) -> Any:
    return GenerationRequestRepository(env.database).get_request(request_id)


def _counts(env: Any, table: str) -> int:
    with env.database.connection() as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def _make_bundle(
    env: Any,
    spec: list[dict[str, Any]],
    *,
    query: str = "calibration",
) -> CollectionResponse:
    """Build a CollectionResponse from real seeded chunks.

    spec item: {document_id, evidence: [chunk_ids], deferred: [chunk_ids],
                text_override: str | None}
    Labels are assigned E1.. in spec order (mirrors bundle labelling).
    """
    documents = DocumentRepository(env.database)
    papers: list[PaperEvidence] = []
    entries: list[EvidenceEntry] = []
    deferred_entries: list[DeferredEntry] = []
    counter = 0
    for position, item in enumerate(spec, start=1):
        doc_id = item["document_id"]
        document = documents.get_document(doc_id)
        assert document is not None
        metadata = documents.get_paper_metadata(doc_id)
        chunks = (
            documents.get_chunks_by_ids(list(item["chunk_ids_all"]))
            if item.get("chunk_ids_all")
            else {}
        )
        paper_entries: list[EvidenceEntry] = []
        for chunk_id in item.get("evidence", []):
            counter += 1
            chunk = chunks[chunk_id]
            entry = EvidenceEntry(
                label=f"E{counter}",
                chunk_id=chunk_id,
                document_id=doc_id,
                parent_id=chunk.parent_id,
                facet_indices=[0],
                section_title=chunk.section_title,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                text=item.get("text_override") or chunk.text,
                text_kind="child",
                score=0.01,
                dense_rank=1,
                dense_score=0.5,
                lexical_rank=1,
                lexical_score=0.5,
            )
            paper_entries.append(entry)
            entries.append(entry)
        for chunk_id in item.get("deferred", []):
            deferred_entries.append(
                DeferredEntry(
                    chunk_id=chunk_id,
                    document_id=doc_id,
                    facet_indices=[0],
                    reason="not_allocated",
                )
            )
        if paper_entries:
            status = "evidence_found"
        elif item.get("deferred"):
            status = "budget_deferred"
        else:
            status = "no_evidence"
        # Patch chunk texts for deferred processing: the service loads
        # them from SQLite, so seeded texts are used as-is.
        papers.append(
            PaperEvidence(
                document_id=doc_id,
                position=position,
                title=metadata.title if metadata else None,
                filename=document.original_filename,
                origin=document.origin.value,
                status=status,  # type: ignore[arg-type]
                facets=[
                    FacetCoverage(
                        document_id=doc_id,
                        facet_index=0,
                        facet=query,
                        status="evidence_found" if paper_entries else "no_evidence",  # type: ignore[arg-type]
                        matched_chunk_count=len(paper_entries),
                    )
                ],
                evidence_chunk_ids=[e.chunk_id for e in paper_entries],
                deferred_chunk_ids=list(item.get("deferred", [])),
                deferred_count=len(item.get("deferred", [])),
            )
        )
    summary = CoverageSummary(
        selected_paper_count=len(papers),
        papers_with_evidence=sum(1 for p in papers if p.status == "evidence_found"),
        papers_without_evidence=sum(
            1 for p in papers if p.status in ("no_evidence", "budget_deferred")
        ),
        papers_with_retrieval_errors=0,
        included_evidence_count=len(entries),
        deferred_evidence_count=len(deferred_entries),
        degraded_facet_count=0,
        rerank_applied_count=0,
        rerank_fallback_count=0,
        complete=True,
        truncated=bool(deferred_entries),
        degraded=False,
    )
    return CollectionResponse(
        query=query,
        facets=[query],
        papers=papers,
        evidence=entries,
        deferred=deferred_entries,
        summary=summary,
        active_index_version="idx-test",
        reranking_enabled=False,
        timings={"total_ms": 1.0},
    )


# ---------------------------------------------------------------------------
# Happy path (real 6A evidence service underneath)
# ---------------------------------------------------------------------------


def test_happy_path_sse_sequence_persistence_and_citations(env: Any) -> None:
    chat_id = _chat(env.client)
    status, events, _ = _answer(env, chat_id)
    assert status == 200
    names = [name for name, _ in events]
    assert names[0] == "status"
    assert events[0][1]["stage"] == "evidence_collecting"
    assert names[1] == "evidence"
    mappings = events[1][1]["mappings"]
    assert [m["label"] for m in mappings] == [
        f"E{i}" for i in range(1, len(mappings) + 1)
    ]
    assert all(m["document_id"] in (env.alpha, env.beta) for m in mappings)
    stages = [p["stage"] for name, p in events if name == "status"]
    assert stages == ["evidence_collecting", "notes_extracting", "synthesizing"]
    notes_status = next(
        p for n, p in events if n == "status" and p["stage"] == "notes_extracting"
    )
    assert notes_status["batch"] == 1
    assert notes_status["total_batches"] == 1
    tokens = "".join(p["text"] for n, p in events if n == "token")
    assert "method:" not in tokens  # notes output is never streamed
    done = dict(events)["done"]
    assert done["text"] == tokens
    assert done["status"] == "completed"
    assert done["citations"], "expected at least the [E1] citation to resolve"
    assert done["citations"][0]["label"] == "E1"
    assert done["coverage"]["selected_paper_count"] == 2
    assert done["rounds_used"] == 0
    assert done["deferred_unprocessed"] == 0

    # Model usage: one notes call (batched, <=4 papers), one synthesis.
    assert env.model.notes_calls == 1
    assert env.model.synthesis_calls == 1
    synthesis_prompt = env.model.synthesis_prompts[0]
    assert "calibration" in synthesis_prompt
    assert f"synthetic findings for doc_{env.alpha}" in synthesis_prompt
    assert f"synthetic findings for doc_{env.beta}" in synthesis_prompt

    row = _request_row(env, done["request_id"])
    assert row.mode == "multi_paper"
    assert row.status is GenerationRequestStatus.COMPLETED
    assert row.matrix_hash and len(row.matrix_hash) == 64
    assert tuple(row.document_ids or ()) == (env.alpha, env.beta)
    assert row.rounds_used == 0
    assert row.coverage is not None
    assert _counts(env, "messages") == 2
    citations = _counts(env, "message_citations")
    assert citations == len(done["citations"]) >= 1


def test_batch_boundaries(env: Any) -> None:
    _install_mp(
        env,
        ScriptedModel(),
        settings=replace(env.settings, multi_paper_notes_max_papers_per_call=2),
    )
    chat_id = _chat(env.client)
    status, events, _ = _answer(
        env,
        chat_id,
        document_ids=[env.alpha, env.beta, env.gamma],
        client_request_id="mp-batch",
    )
    assert status == 200
    assert env.model.notes_calls == 2  # ceil(3 papers / 2 per call)
    batches = [
        (p["batch"], p["total_batches"])
        for n, p in events
        if n == "status" and p["stage"] == "notes_extracting"
    ]
    assert batches == [(1, 2), (2, 2)]
    assert dict(events)["done"]["status"] == "completed"


def test_idempotent_replay_no_new_calls(env: Any) -> None:
    chat_id = _chat(env.client)
    status1, events1, _ = _answer(env, chat_id, client_request_id="mp-replay")
    assert status1 == 200
    done1 = dict(events1)["done"]
    calls_after_first = (env.model.notes_calls, env.model.synthesis_calls)
    messages_after_first = _counts(env, "messages")

    _status2, events2, _ = _answer(env, chat_id, client_request_id="mp-replay")
    done2 = dict(events2)["done"]
    assert done2["request_id"] == done1["request_id"]
    assert done2["text"] == done1["text"]
    assert (env.model.notes_calls, env.model.synthesis_calls) == calls_after_first
    assert _counts(env, "messages") == messages_after_first
    stages = [p["stage"] for n, p in events2 if n == "status"]
    assert stages[0] == "replaying"


def test_client_request_conflict_on_different_payload(env: Any) -> None:
    chat_id = _chat(env.client)
    status, _events, _ = _answer(env, chat_id, client_request_id="mp-conflict")
    assert status == 200
    status2, _e2, body = _answer(
        env, chat_id, query="different question", client_request_id="mp-conflict"
    )
    assert status2 == 409
    assert body["error"]["code"] == "client_request_id_conflict"


def test_missing_model_is_409_and_search_still_works(env: Any) -> None:
    unconfigured = ScriptedModel()
    unconfigured.model_id = None  # type: ignore[assignment]
    _install_mp(env, unconfigured, settings=env.settings)
    chat_id = _chat(env.client)
    status, _events, body = _answer(env, chat_id, client_request_id="mp-nomodel")
    assert status == 409
    assert body["error"]["code"] == "generation_not_configured"
    assert _counts(env, "generation_requests") == 0
    search = env.client.post("/api/v1/search", json={"query": "calibration"})
    assert search.status_code == 200


def test_unknown_chat_is_404(env: Any) -> None:
    status, _events, body = _answer(env, "no-such-chat", client_request_id="mp-404")
    assert status == 404
    assert body["error"]["code"] == "chat_not_found"


def test_in_progress_duplicate_rejected(env: Any) -> None:
    svc = env.mp
    chat_id = _chat(env.client)
    prepared = svc.prepare_multi_paper(
        chat_id=chat_id,
        query="calibration",
        document_ids=[env.alpha, env.beta],
        subquestions=None,
        client_request_id="mp-inprog",
    )
    assert isinstance(prepared, PreparedMultiPaper)
    with pytest.raises(RequestInProgress):
        svc.prepare_multi_paper(
            chat_id=chat_id,
            query="calibration",
            document_ids=[env.alpha, env.beta],
            subquestions=None,
            client_request_id="mp-inprog",
        )
    list(svc.stream_multi_paper(prepared))  # drain to completion, release slot


def test_busy_when_slot_held(env: Any) -> None:
    svc = env.mp
    chat_id = _chat(env.client)
    prepared = svc.prepare_multi_paper(
        chat_id=chat_id,
        query="calibration",
        document_ids=[env.alpha, env.beta],
        subquestions=None,
        client_request_id="mp-busy-1",
    )
    with pytest.raises(GenerationBusy):
        svc.prepare_multi_paper(
            chat_id=chat_id,
            query="calibration",
            document_ids=[env.alpha, env.beta],
            subquestions=None,
            client_request_id="mp-busy-2",
        )
    list(svc.stream_multi_paper(prepared))


def test_unknown_paper_persisted_failed_sse_error(env: Any) -> None:
    chat_id = _chat(env.client)
    status, events, _ = _answer(
        env,
        chat_id,
        document_ids=[env.alpha, "missing-paper-id"],
        client_request_id="mp-unknown",
    )
    assert status == 200
    names = [n for n, _ in events]
    assert names == ["status", "error"]
    assert events[-1][1]["code"] == "invalid_selection"
    assert env.model.notes_calls == 0
    assert env.model.synthesis_calls == 0
    rows = GenerationRequestRepository(env.database).list_by_chat(chat_id)
    assert len(rows) == 1
    assert rows[0].status is GenerationRequestStatus.FAILED
    assert rows[0].mode == "multi_paper"
    assert _counts(env, "messages") == 1  # user persisted, no assistant


def test_matrix_incomplete_persisted_failed_no_model_calls(env: Any) -> None:
    stub = StubEvidence(
        exc=EvidenceCollectionError(
            409, "rebuild_required", "configuration conflicts with active index"
        )
    )
    _install_mp(env, ScriptedModel(), evidence=cast(Any, stub))
    chat_id = _chat(env.client)
    status, events, _ = _answer(env, chat_id, client_request_id="mp-incomplete")
    assert status == 200
    assert [n for n, _ in events] == ["status", "error"]
    assert events[-1][1]["code"] == "rebuild_required"
    assert env.model.notes_calls == 0 and env.model.synthesis_calls == 0
    row = GenerationRequestRepository(env.database).list_by_chat(chat_id)[0]
    assert row.status is GenerationRequestStatus.FAILED
    assert "rebuild_required" in (row.error_message or "")


def test_all_no_evidence_deterministic_no_synthesis(env: Any) -> None:
    a_ids = _chunk_ids(env, env.alpha)
    b_ids = _chunk_ids(env, env.beta)
    bundle = _make_bundle(
        env,
        [
            {"document_id": env.alpha, "evidence": [], "chunk_ids_all": a_ids},
            {"document_id": env.beta, "evidence": [], "chunk_ids_all": b_ids},
        ],
    )
    stub = StubEvidence(bundle=bundle)
    _install_mp(env, ScriptedModel(), evidence=cast(Any, stub))
    chat_id = _chat(env.client)
    status, events, _ = _answer(env, chat_id, client_request_id="mp-noev")
    assert status == 200
    done = dict(events)["done"]
    assert done["text"] == "Insufficient evidence in the selected papers."
    assert done["citations"] == []
    assert env.model.synthesis_calls == 0
    assert env.model.notes_calls == 0
    row = _request_row(env, done["request_id"])
    assert row.status is GenerationRequestStatus.COMPLETED
    assert stub.calls == 1


def test_no_evidence_paper_note_and_coverage(env: Any) -> None:
    a_ids = _chunk_ids(env, env.alpha)
    b_ids = _chunk_ids(env, env.beta)
    bundle = _make_bundle(
        env,
        [
            {"document_id": env.alpha, "evidence": a_ids[:1], "chunk_ids_all": a_ids},
            {"document_id": env.beta, "evidence": [], "chunk_ids_all": b_ids},
        ],
    )
    _install_mp(env, ScriptedModel(), evidence=cast(Any, StubEvidence(bundle=bundle)))
    chat_id = _chat(env.client)
    status, events, _ = _answer(env, chat_id, client_request_id="mp-mixed")
    assert status == 200
    synthesis_prompt = env.model.synthesis_prompts[0]
    assert "No relevant evidence was retrieved for this paper" in synthesis_prompt
    assert f"doc_{env.beta}" in synthesis_prompt
    done = dict(events)["done"]
    papers = {p["document_id"]: p["status"] for p in done["coverage"]["papers"]}
    assert papers == {env.alpha: "evidence_found", env.beta: "no_evidence"}


def test_malformed_notes_fail_without_answer(env: Any) -> None:
    _install_mp(env, ScriptedModel(notes_handler=lambda prompt: "total garbage"))
    chat_id = _chat(env.client)
    status, events, _ = _answer(env, chat_id, client_request_id="mp-malformed")
    assert status == 200
    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "notes_malformed"
    assert env.model.synthesis_calls == 0
    row = GenerationRequestRepository(env.database).list_by_chat(chat_id)[0]
    assert row.status is GenerationRequestStatus.FAILED
    assert _counts(env, "messages") == 1  # no fabricated assistant answer


def test_unknown_label_in_notes_fails(env: Any) -> None:
    def handler(prompt: str) -> str:
        return default_notes_handler(prompt).replace("[E1]", "[E99]", 1)

    _install_mp(env, ScriptedModel(notes_handler=handler))
    chat_id = _chat(env.client)
    status, events, _ = _answer(env, chat_id, client_request_id="mp-badlabel")
    assert status == 200
    assert events[-1][1]["code"] == "notes_malformed"
    assert env.model.synthesis_calls == 0


def test_notes_truncated_by_output_limit_fails(env: Any) -> None:
    _install_mp(env, ScriptedModel(notes_info={"done_reason": "length"}))
    chat_id = _chat(env.client)
    _status, events, _ = _answer(env, chat_id, client_request_id="mp-truncated-notes")
    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "notes_truncated"


# ---------------------------------------------------------------------------
# Deferred evidence rounds (stubbed bundle, real chunk texts)
# ---------------------------------------------------------------------------


def _deferred_bundle(env: Any, *, deferred_count: int) -> Any:
    a_ids = _chunk_ids(env, env.alpha)
    b_ids = _chunk_ids(env, env.beta)
    return _make_bundle(
        env,
        [
            {
                "document_id": env.alpha,
                "evidence": a_ids[:1],
                "deferred": a_ids[1 : 1 + deferred_count],
                "chunk_ids_all": a_ids,
            },
            {
                "document_id": env.beta,
                "evidence": b_ids[:1],
                "chunk_ids_all": b_ids,
            },
        ],
    )


def test_deferred_rounds_fully_processed(env: Any) -> None:
    bundle = _deferred_bundle(env, deferred_count=4)
    _install_mp(
        env,
        ScriptedModel(),
        evidence=cast(Any, StubEvidence(bundle=bundle)),
        settings=replace(
            env.settings,
            multi_paper_deferred_per_round=2,
            multi_paper_max_deferred_rounds=2,
        ),
    )
    chat_id = _chat(env.client)
    status, events, _ = _answer(env, chat_id, client_request_id="mp-deferred-ok")
    assert status == 200
    done = dict(events)["done"]
    assert done["status"] == "completed"
    assert done["rounds_used"] == 2
    assert done["deferred_unprocessed"] == 0
    assert not any("not processed" in w for w in done["warnings"])
    # 1 primary notes call + 2 deferred rounds (alpha only).
    assert env.model.notes_calls == 3
    assert "Additional deferred context" in env.model.synthesis_prompts[0]


def test_deferred_unprocessed_warned_when_bounds_exhausted(env: Any) -> None:
    bundle = _deferred_bundle(env, deferred_count=4)
    _install_mp(
        env,
        ScriptedModel(),
        evidence=cast(Any, StubEvidence(bundle=bundle)),
        settings=replace(
            env.settings,
            multi_paper_deferred_per_round=2,
            multi_paper_max_deferred_rounds=1,
        ),
    )
    chat_id = _chat(env.client)
    _status, events, _ = _answer(env, chat_id, client_request_id="mp-deferred-warn")
    done = dict(events)["done"]
    assert done["status"] == "completed"
    assert done["rounds_used"] == 1
    assert done["deferred_unprocessed"] == 2
    assert any("not processed" in w for w in done["warnings"])
    alpha_cov = next(
        p for p in done["coverage"]["papers"] if p["document_id"] == env.alpha
    )
    assert alpha_cov["deferred_unprocessed_count"] == 2
    assert alpha_cov["status"] == "evidence_found"


def test_deferred_missing_chunk_counted_unprocessed(env: Any) -> None:
    a_ids = _chunk_ids(env, env.alpha)
    b_ids = _chunk_ids(env, env.beta)
    bundle = _make_bundle(
        env,
        [
            {
                "document_id": env.alpha,
                "evidence": a_ids[:1],
                "deferred": ["ghost-chunk-not-in-db", a_ids[1]],
                "chunk_ids_all": a_ids,
            },
            {
                "document_id": env.beta,
                "evidence": b_ids[:1],
                "chunk_ids_all": b_ids,
            },
        ],
    )
    # DeferredEntry chunk ids need not exist for bundle construction;
    # the service loads texts from SQLite and finds the ghost missing.
    _install_mp(
        env,
        ScriptedModel(),
        evidence=cast(Any, StubEvidence(bundle=bundle)),
        settings=replace(
            env.settings,
            multi_paper_deferred_per_round=4,
            multi_paper_max_deferred_rounds=1,
        ),
    )
    chat_id = _chat(env.client)
    _status, events, _ = _answer(env, chat_id, client_request_id="mp-deferred-ghost")
    done = dict(events)["done"]
    assert done["status"] == "completed"
    assert done["deferred_unprocessed"] == 1
    assert any("not processed" in w for w in done["warnings"])


# ---------------------------------------------------------------------------
# Citations against the bundle label map
# ---------------------------------------------------------------------------


def test_e10_valid_and_e11_invalid(env: Any) -> None:
    a_ids = _chunk_ids(env, env.alpha)
    assert len(a_ids) >= 10
    bundle = _make_bundle(
        env,
        [
            {
                "document_id": env.alpha,
                "evidence": a_ids[:10],
                "chunk_ids_all": a_ids,
            },
            {
                "document_id": env.beta,
                "evidence": [],
                "chunk_ids_all": _chunk_ids(env, env.beta),
            },
        ],
    )
    model = ScriptedModel(synthesis_script=["ten [E10] and one [E1] and bad [E11]"])
    _install_mp(env, model, evidence=cast(Any, StubEvidence(bundle=bundle)))
    chat_id = _chat(env.client)
    _status, events, _ = _answer(env, chat_id, client_request_id="mp-e10")
    done = dict(events)["done"]
    assert [c["label"] for c in done["citations"]] == ["E10", "E1"]
    assert done["invalid_labels"] == ["E11"]
    assert any("invalid citation labels" in w for w in done["warnings"])
    row = _request_row(env, done["request_id"])
    assert row.status is GenerationRequestStatus.COMPLETED


def test_context_truncation_recorded(env: Any) -> None:
    a_ids = _chunk_ids(env, env.alpha)
    bundle = _make_bundle(
        env,
        [
            {
                "document_id": env.alpha,
                "evidence": a_ids[:6],
                "text_override": "word " * 800,
                "chunk_ids_all": a_ids,
            },
            {
                "document_id": env.beta,
                "evidence": [],
                "chunk_ids_all": _chunk_ids(env, env.beta),
            },
        ],
        query="calibration",
    )
    _install_mp(
        env,
        ScriptedModel(),
        evidence=cast(Any, StubEvidence(bundle=bundle)),
        settings=replace(env.settings, num_ctx=4096, num_predict=256),
    )
    chat_id = _chat(env.client)
    _status, events, _ = _answer(env, chat_id, client_request_id="mp-ctx")
    done = dict(events)["done"]
    assert done["status"] == "completed"
    assert done.get("context_truncated") is True
    assert done["coverage"]["context_omitted_labels"]
    assert any("context budget" in w for w in done["warnings"])


# ---------------------------------------------------------------------------
# Cancellation (shared registry with the single-paper service)
# ---------------------------------------------------------------------------


def _wait_for(predicate: Any, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_cancellation_mid_synthesis(env: Any) -> None:
    gate = threading.Event()
    model = ScriptedModel(synthesis_script=["partial ", "rest"], synthesis_gate=gate)
    svc = _install_mp(env, model)
    chat_id = _chat(env.client)
    prepared = svc.prepare_multi_paper(
        chat_id=chat_id,
        query="calibration",
        document_ids=[env.alpha, env.beta],
        subquestions=None,
        client_request_id="mp-cancel-synth",
    )
    events: list[Any] = []
    errors: list[BaseException] = []

    def consume() -> None:
        try:
            events.extend(svc.stream_multi_paper(prepared))
        except BaseException as exc:  # noqa: BLE001 - thread failure capture
            errors.append(exc)

    thread = threading.Thread(target=consume)
    thread.start()
    assert _wait_for(lambda: any(isinstance(e, StreamToken) for e in events))
    # Cancel through the *single-paper* service: the registry is shared.
    env.generation.request_cancel(prepared.request.id)
    gate.set()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert errors == []
    assert isinstance(events[-1], StreamCancelled)
    assert events[-1].partial_text == "partial "
    row = _request_row(env, prepared.request.id)
    assert row.status is GenerationRequestStatus.CANCELLED
    with env.database.connection() as conn:
        assistant_texts = [
            r[0]
            for r in conn.execute(
                "SELECT content FROM messages WHERE role = 'assistant'"
            ).fetchall()
        ]
    assert assistant_texts == ["partial "]


def test_cancellation_mid_notes(env: Any) -> None:
    gate = threading.Event()
    model = ScriptedModel(notes_gate=gate)
    svc = _install_mp(env, model)
    chat_id = _chat(env.client)
    prepared = svc.prepare_multi_paper(
        chat_id=chat_id,
        query="calibration",
        document_ids=[env.alpha, env.beta],
        subquestions=None,
        client_request_id="mp-cancel-notes",
    )
    events: list[Any] = []
    errors: list[BaseException] = []

    def consume() -> None:
        try:
            events.extend(svc.stream_multi_paper(prepared))
        except BaseException as exc:  # noqa: BLE001 - thread failure capture
            errors.append(exc)

    thread = threading.Thread(target=consume)
    thread.start()
    assert _wait_for(lambda: model.notes_calls >= 1)
    env.generation.request_cancel(prepared.request.id)
    gate.set()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert errors == []
    assert isinstance(events[-1], StreamCancelled)
    assert model.synthesis_calls == 0
    row = _request_row(env, prepared.request.id)
    assert row.status is GenerationRequestStatus.CANCELLED
    assert _counts(env, "messages") == 1


# ---------------------------------------------------------------------------
# Reconciliation, read-only guarantees, direct endpoints unchanged
# ---------------------------------------------------------------------------


def test_startup_reconciliation_marks_multi_paper_interrupted(env: Any) -> None:
    chat_id = _chat(env.client)
    requests = GenerationRequestRepository(env.database)
    record = requests.create_request(
        request_id="mp-orphan",
        chat_id=chat_id,
        client_request_id="mp-orphan-client",
        user_message_id=None,
        query="calibration",
        document_ids=[env.alpha, env.beta],
        origin=None,
        evidence_limit=None,
        model="fake-qwen:2b",
        mode="multi_paper",
        subquestions=["calibration"],
        matrix_hash="abc123",
    )
    assert record.mode == "multi_paper"
    assert env.generation.reconcile_interrupted() == 1
    reconciled = _request_row(env, "mp-orphan")
    assert reconciled.status is GenerationRequestStatus.INTERRUPTED


def test_read_only_documents_and_index(env: Any) -> None:
    chat_id = _chat(env.client)
    before = {
        table: _counts(env, table)
        for table in ("documents", "chunks", "parent_sections", "index_manifests")
    }
    status, events, _ = _answer(env, chat_id, client_request_id="mp-readonly")
    assert status == 200
    assert dict(events)["done"]["status"] == "completed"
    after = {
        table: _counts(env, table)
        for table in ("documents", "chunks", "parent_sections", "index_manifests")
    }
    assert after == before
    assert _counts(env, "messages") == 2


def test_direct_endpoints_unchanged(env: Any) -> None:
    # Point the evidence endpoint at the fake-backed service too
    # (the lifespan one wraps the real embedded/Qdrant clients).
    env.app.state.multi_paper_evidence_service = env.evidence
    search = env.client.post("/api/v1/search", json={"query": "calibration"})
    assert search.status_code == 200
    evidence = env.client.post(
        "/api/v1/reasoning/evidence",
        json={"query": "calibration", "document_ids": [env.alpha, env.beta]},
    )
    assert evidence.status_code == 200
    chat_id = _chat(env.client)
    with env.client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={
            "chat_id": chat_id,
            "query": "calibration",
            "client_request_id": "single-1",
        },
    ) as response:
        assert response.status_code == 200
        events = _parse_sse(list(response.iter_lines()))
    done = dict(events)["done"]
    assert done["text"].startswith("single-paper answer")
    assert "coverage" not in done


# ---------------------------------------------------------------------------
# Notes parser strictness (direct unit tests)
# ---------------------------------------------------------------------------


def _note_block(doc_id: str, labels: str = "[E1]") -> str:
    return (
        f"PAPER doc_{doc_id}\n"
        "status: evidence_found\n"
        "method: m\n"
        "dataset: d\n"
        "findings: f\n"
        "limitations: none\n"
        f"evidence: {labels}\n"
        "missing: x"
    )


def test_parse_notes_missing_paper_rejected() -> None:
    expected = {"doc-a": frozenset({"E1"}), "doc-b": frozenset({"E2"})}
    with pytest.raises(NotesParseError):
        parse_notes(_note_block("doc-a"), expected, evidence_kind="label")


def test_parse_notes_unknown_label_rejected() -> None:
    expected = {"doc-a": frozenset({"E1"})}
    with pytest.raises(NotesParseError):
        parse_notes(
            _note_block("doc-a", labels="[E9]"), expected, evidence_kind="label"
        )


def test_parse_notes_duplicate_field_rejected() -> None:
    expected = {"doc-a": frozenset({"E1"})}
    text = _note_block("doc-a") + "\nmethod: again"
    with pytest.raises(NotesParseError):
        parse_notes(text, expected, evidence_kind="label")


def test_parse_notes_valid_roundtrip() -> None:
    expected = {"doc-a": frozenset({"E1", "E2"})}
    notes = parse_notes(
        _note_block("doc-a", labels="[E2], [E1]"), expected, evidence_kind="label"
    )
    assert notes["doc-a"].evidence_labels == ("E2", "E1")

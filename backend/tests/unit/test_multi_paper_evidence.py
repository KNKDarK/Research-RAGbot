"""Phase 6A multi-paper evidence collection tests.

Uses fake providers and a temporary SQLite database only — no
generation model, no real reranker, no Qdrant, no GPU. Scripted
``StubRetrieval`` results include a three-paper synthetic fixture
(several-chunk paper, one-chunk paper, no-evidence paper, evidence
repeated across facets, budget deferral, one scoped retrieval
failure). Synthetic fixtures exercise collection machinery only;
they are not evidence of retrieval quality on real data.
"""

from __future__ import annotations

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
from ragbot.ingestion.import_service import DocumentImportService
from ragbot.ingestion.indexing_worker import IndexingWorker
from ragbot.ingestion.worker import IngestionWorker
from ragbot.main import create_app
from ragbot.reasoning.evidence import MultiPaperEvidenceService
from ragbot.retrieval.evidence import EvidenceItem
from ragbot.retrieval.service import (
    RetrievalDiagnostics,
    RetrievalIndexUnavailable,
    RetrievalRebuildRequired,
    RetrievalResult,
    RetrievalService,
)
from ragbot.storage.database import Database
from ragbot.storage.documents import DocumentRepository
from ragbot.storage.files import ContentAddressedFileStore
from tests.unit.fakes import FakeEmbedder, FakeVectorIndex

QUERY = "zephyrquill calibration"


def _body(term: str, sections: int = 24) -> str:
    parts = []
    for i in range(sections):
        parts.append(
            f"## Section {i}\nThe {term} mechanism {i} shows distinctive "
            "calibration behaviour under repeated synthetic measurement "
            f"conditions in paragraph block {i} with supporting detail."
        )
    return "\n\n".join(parts)


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "RAG_APP_DATA_DIR": str(tmp_path / "appdata"),
            "RAG_EMBED_MODEL": "fake-embed",
        }
    )


@pytest.fixture()
def env(tmp_path: Path, settings: Settings):  # type: ignore[no-untyped-def]
    """App + seeded ready papers alpha/beta with fake indexing."""
    app = create_app(settings)
    embedder = FakeEmbedder(dimension=4)
    vector_index = FakeVectorIndex()
    with TestClient(app) as client:
        database: Database = app.state.database
        incoming = tmp_path / "incoming"
        incoming.mkdir(exist_ok=True)

        def import_paper(name: str, text: str, *, run_workers: bool = True) -> str:
            path = incoming / name
            path.write_text(text, encoding="utf-8")
            importer = DocumentImportService(
                database, ContentAddressedFileStore(settings.resolved_files_dir)
            )
            result = importer.import_path(path, origin=DocumentOrigin.UPLOADED)
            if run_workers:
                IngestionWorker(database, settings).run_until_idle()
                IndexingWorker(
                    database, settings, embedder=embedder, vector_index=vector_index
                ).run_until_idle()
            return result.document.id

        alpha = import_paper("alpha.txt", _body("zephyrquill"))
        beta = import_paper("beta.txt", _body("quixotically"))
        yield SimpleNamespace(
            app=app,
            client=client,
            database=database,
            settings=settings,
            embedder=embedder,
            vector_index=vector_index,
            import_paper=import_paper,
            alpha=alpha,
            beta=beta,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class StubRetrieval:
    """Scripted RetrievalService stand-in keyed by (document_id, facet)."""

    def __init__(self, script: dict[tuple[str, str], Any]) -> None:
        self._script = script
        self.calls: list[tuple[str, str, int | None]] = []
        self.max_concurrent = 0
        self._inflight = 0
        self._lock = threading.Lock()

    def search(
        self,
        query: str,
        *,
        document_ids: Any = None,
        origin: Any = None,
        limit: int | None = None,
    ) -> RetrievalResult:
        assert document_ids is not None and len(document_ids) == 1, (
            "fan-out must always scope to exactly one paper"
        )
        with self._lock:
            self._inflight += 1
            self.max_concurrent = max(self.max_concurrent, self._inflight)
        try:
            time.sleep(0.01)
            self.calls.append((document_ids[0], query, limit))
            outcome = self._script[(document_ids[0], query)]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        finally:
            with self._lock:
                self._inflight -= 1


def _install(env: Any, stub: Any, settings: Settings | None = None) -> None:
    env.app.state.multi_paper_evidence_service = MultiPaperEvidenceService(
        env.database,
        settings if settings is not None else env.settings,
        cast(RetrievalService, stub),
    )


def _item(
    chunk_id: str,
    document_id: str,
    *,
    text: str = "synthetic chunk text",
    rrf_score: float = 0.01,
    rerank_score: float | None = None,
) -> EvidenceItem:
    return EvidenceItem(
        label="EX",
        chunk_id=chunk_id,
        document_id=document_id,
        parent_id="parent-synthetic",
        filename="paper.txt",
        title=None,
        origin=DocumentOrigin.UPLOADED,
        section_title="Synthetic",
        page_start=1,
        page_end=1,
        text=text,
        text_kind="child",
        truncated=False,
        parent_label=None,
        dense_rank=1,
        dense_score=0.5,
        lexical_rank=1,
        lexical_score=0.5,
        rrf_score=rrf_score,
        estimated_tokens=10,
        rerank_score=rerank_score,
    )


def _result(
    items: list[EvidenceItem],
    *,
    degraded: bool = False,
    rerank_applied: bool = False,
    rerank_candidates: int = 0,
    rerank_error: str | None = None,
) -> RetrievalResult:
    return RetrievalResult(
        query="q",
        document_ids=None,
        origin=None,
        limit_applied=max(len(items), 1),
        evidence=tuple(items),
        count=len(items),
        truncated=False,
        estimated_tokens=10 * len(items),
        timing_ms={},
        diagnostics=RetrievalDiagnostics(
            degraded=degraded,
            dense_candidates=len(items),
            lexical_candidates=len(items),
            fused_candidates=len(items),
            dense_error=None,
            lexical_error=None,
            rerank_applied=rerank_applied,
            rerank_candidates=rerank_candidates,
            rerank_error=rerank_error,
        ),
    )


def _chunk_ids(env: Any, document_id: str) -> list[str]:
    return [c.id for c in DocumentRepository(env.database).list_chunks(document_id)]


def _ensure_chunks(env: Any, document_id: str, n: int) -> list[str]:
    ids = _chunk_ids(env, document_id)
    if len(ids) >= n:
        return ids
    with env.database.connection() as conn:
        row = conn.execute(
            "SELECT * FROM chunks WHERE document_id = ? ORDER BY ordinal LIMIT 1",
            (document_id,),
        ).fetchone()
        data = dict(row)
        columns = list(data.keys())
        for i in range(n - len(ids)):
            clone = dict(data)
            clone["id"] = f"clone-{document_id[:8]}-{i}-synthetic"
            clone["ordinal"] = int(data["ordinal"]) + 1000 + i
            clone["text"] = f"cloned synthetic chunk {i}"
            placeholders = ", ".join("?" * len(columns))
            conn.execute(
                f"INSERT INTO chunks ({', '.join(columns)}) VALUES ({placeholders})",
                [clone[c] for c in columns],
            )
    return _chunk_ids(env, document_id)


def _post(env: Any, **overrides: Any) -> Any:
    payload: dict[str, Any] = {
        "query": QUERY,
        "document_ids": [env.alpha, env.beta],
    }
    payload.update(overrides)
    return env.client.post("/api/v1/reasoning/evidence", json=payload)


def _counts(database: Database) -> dict[str, int]:
    tables = (
        "documents",
        "chunks",
        "parent_sections",
        "paper_metadata",
        "index_manifests",
        "chats",
        "messages",
        "generation_requests",
    )
    with database.connection() as conn:
        return {
            table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in tables
        }


def _sql(env: Any, statement: str, params: tuple[Any, ...] = ()) -> None:
    with env.database.connection() as conn:
        conn.execute(statement, params)


# ---------------------------------------------------------------------------
# Config defaults
# ---------------------------------------------------------------------------


def test_config_multi_paper_defaults() -> None:
    s = Settings()
    assert (
        s.multi_paper_min_papers,
        s.multi_paper_max_papers,
        s.multi_paper_max_subquestions,
        s.multi_paper_max_tasks,
        s.multi_paper_per_paper_limit,
        s.multi_paper_total_limit,
        s.multi_paper_concurrency,
    ) == (2, 12, 3, 36, 4, 36, 1)


# ---------------------------------------------------------------------------
# Request / scope validation
# ---------------------------------------------------------------------------


def test_empty_selection_rejected(env: Any) -> None:
    response = _post(env, document_ids=[])
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_single_paper_rejected(env: Any) -> None:
    response = _post(env, document_ids=[env.alpha])
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_duplicate_ids_rejected(env: Any) -> None:
    response = _post(env, document_ids=[env.alpha, env.alpha])
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_unknown_field_rejected(env: Any) -> None:
    # No caller-supplied model/candidate overrides exist.
    response = _post(env, model="something-else")
    assert response.status_code == 422


def test_blank_subquestion_rejected(env: Any) -> None:
    response = _post(env, subquestions=["   "])
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_duplicate_subquestions_after_normalization(env: Any) -> None:
    response = _post(env, subquestions=["Limits of zephyr", "limits  of   zephyr"])
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_too_many_subquestions_rejected(env: Any) -> None:
    response = _post(env, subquestions=["a", "b", "c", "d"])
    assert response.status_code == 422


def test_per_paper_limit_above_bound_rejected(env: Any) -> None:
    response = _post(env, per_paper_limit=99)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_task_cap_rejected_before_fanout(env: Any) -> None:
    stub = StubRetrieval({})
    _install(env, stub, replace(env.settings, multi_paper_max_tasks=5))
    response = _post(env, subquestions=["one", "two", "three"])
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    assert stub.calls == []


def test_configured_max_papers_enforced(env: Any) -> None:
    gamma = env.import_paper("gamma.txt", _body("woozle"))
    stub = StubRetrieval({})
    _install(env, stub, replace(env.settings, multi_paper_max_papers=2))
    response = _post(env, document_ids=[env.alpha, env.beta, gamma])
    assert response.status_code == 422
    assert "at most 2" in response.json()["error"]["message"]
    assert stub.calls == []


# ---------------------------------------------------------------------------
# Prevalidation (before any fan-out)
# ---------------------------------------------------------------------------


def _selection_statuses(response: Any) -> list[dict[str, Any]]:
    return response.json()["error"]["details"]["papers"]


def test_unknown_paper_fails_before_fanout(env: Any) -> None:
    stub = StubRetrieval({})
    _install(env, stub)
    response = _post(env, document_ids=[env.alpha, "missing-document-id"])
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_selection"
    statuses = _selection_statuses(response)
    assert [s["status"] for s in statuses] == ["ok", "not_found"]
    assert statuses[1]["document_id"] == "missing-document-id"
    assert stub.calls == []


def test_queued_paper_not_ready(env: Any) -> None:
    gamma = env.import_paper("gamma.txt", _body("woozle"), run_workers=False)
    stub = StubRetrieval({})
    _install(env, stub)
    response = _post(env, document_ids=[env.alpha, gamma])
    assert response.status_code == 422
    statuses = _selection_statuses(response)
    assert statuses[1]["status"] == "not_ready"
    assert "queued" in statuses[1]["detail"]
    assert stub.calls == []


def test_failed_paper_not_ready(env: Any) -> None:
    _sql(env, "UPDATE documents SET status = 'failed' WHERE id = ?", (env.beta,))
    _install(env, StubRetrieval({}))
    response = _post(env)
    assert response.status_code == 422
    statuses = _selection_statuses(response)
    assert statuses[1]["status"] == "not_ready"
    assert "failed" in statuses[1]["detail"]


def test_stale_index_paper_rejected(env: Any) -> None:
    _sql(
        env,
        "UPDATE documents SET index_version = 'idx-stale-0' WHERE id = ?",
        (env.beta,),
    )
    _install(env, StubRetrieval({}))
    response = _post(env)
    assert response.status_code == 422
    statuses = _selection_statuses(response)
    assert statuses[1]["status"] == "stale_index"
    assert "rebuild" in statuses[1]["detail"]


def test_paper_without_chunks_rejected(env: Any) -> None:
    _sql(env, "DELETE FROM chunks WHERE document_id = ?", (env.beta,))
    _install(env, StubRetrieval({}))
    response = _post(env)
    assert response.status_code == 422
    statuses = _selection_statuses(response)
    assert statuses[1]["status"] == "no_chunks"


def test_no_active_index_is_index_unavailable(env: Any) -> None:
    _sql(env, "DELETE FROM index_manifests")
    stub = StubRetrieval({})
    _install(env, stub)
    response = _post(env)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "index_unavailable"
    assert stub.calls == []


# ---------------------------------------------------------------------------
# Collection behaviour (scripted stub retrieval)
# ---------------------------------------------------------------------------


def test_two_papers_default_facet_is_query(env: Any) -> None:
    a1 = _ensure_chunks(env, env.alpha, 1)[0]
    b1 = _ensure_chunks(env, env.beta, 1)[0]
    stub = StubRetrieval(
        {
            (env.alpha, QUERY): _result([_item(a1, env.alpha)]),
            (env.beta, QUERY): _result([_item(b1, env.beta)]),
        }
    )
    _install(env, stub)
    response = _post(env)
    assert response.status_code == 200
    body = response.json()
    assert body["facets"] == [QUERY]
    assert body["query"] == QUERY
    # One scoped call per paper, with the default per-paper limit.
    assert sorted(call[0] for call in stub.calls) == sorted([env.alpha, env.beta])
    assert all(call[2] == 4 for call in stub.calls)
    assert [
        (e["label"], e["chunk_id"], e["document_id"]) for e in body["evidence"]
    ] == [
        ("E1", a1, env.alpha),
        ("E2", b1, env.beta),
    ]
    assert body["summary"] == {
        "selected_paper_count": 2,
        "papers_with_evidence": 2,
        "papers_without_evidence": 0,
        "papers_with_retrieval_errors": 0,
        "included_evidence_count": 2,
        "deferred_evidence_count": 0,
        "degraded_facet_count": 0,
        "rerank_applied_count": 0,
        "rerank_fallback_count": 0,
        "complete": True,
        "truncated": False,
        "degraded": False,
    }
    assert [p["status"] for p in body["papers"]] == [
        "evidence_found",
        "evidence_found",
    ]
    assert body["papers"][0]["position"] == 1
    assert body["active_index_version"]
    assert body["reranking_enabled"] is False
    assert set(body["timings"]) == {
        "prevalidation_ms",
        "fanout_ms",
        "allocation_ms",
        "total_ms",
    }


def test_three_paper_synthetic_matrix(env: Any) -> None:
    """Synthetic machinery fixture (not a quality claim):

    alpha has several chunks and repeats a2 across facets; beta has
    one chunk; gamma finds nothing; total budget 3 defers one chunk.
    """
    gamma = env.import_paper("gamma.txt", _body("woozle"))
    a1, a2, a3 = _ensure_chunks(env, env.alpha, 3)[:3]
    b1 = _ensure_chunks(env, env.beta, 1)[0]
    facet_one, facet_two = "facet one", "facet two"
    stub = StubRetrieval(
        {
            (env.alpha, facet_one): _result(
                [_item(a1, env.alpha), _item(a2, env.alpha)]
            ),
            (env.alpha, facet_two): _result(
                [_item(a2, env.alpha), _item(a3, env.alpha)]
            ),
            (env.beta, facet_one): _result([_item(b1, env.beta)]),
            (env.beta, facet_two): _result([]),
            (gamma, facet_one): _result([]),
            (gamma, facet_two): _result([]),
        }
    )
    _install(env, stub, replace(env.settings, multi_paper_total_limit=3))
    response = env.client.post(
        "/api/v1/reasoning/evidence",
        json={
            "query": QUERY,
            "document_ids": [env.alpha, env.beta, gamma],
            "subquestions": [facet_one, facet_two],
        },
    )
    assert response.status_code == 200
    body = response.json()

    # Labels: canonical paper order, then allocated order. a2 deduped
    # across facets keeping both associations; a3 deferred.
    assert [(e["label"], e["chunk_id"]) for e in body["evidence"]] == [
        ("E1", a1),
        ("E2", a2),
        ("E3", b1),
    ]
    by_chunk = {e["chunk_id"]: e for e in body["evidence"]}
    assert by_chunk[a2]["facet_indices"] == [0, 1]
    assert body["deferred"] == [
        {
            "chunk_id": a3,
            "document_id": env.alpha,
            "facet_indices": [1],
            "reason": "not_allocated",
        }
    ]
    alpha_row, beta_row, gamma_row = body["papers"]
    assert alpha_row["status"] == "evidence_found"
    assert alpha_row["evidence_chunk_ids"] == [a1, a2]
    assert alpha_row["deferred_chunk_ids"] == [a3]
    assert alpha_row["deferred_count"] == 1
    assert [f["status"] for f in alpha_row["facets"]] == [
        "evidence_found",
        "evidence_found",
    ]
    assert alpha_row["facets"][1]["matched_chunk_count"] == 2
    assert [f["status"] for f in beta_row["facets"]] == [
        "evidence_found",
        "no_evidence",
    ]
    assert gamma_row["status"] == "no_evidence"
    assert gamma_row["evidence_chunk_ids"] == []
    summary = body["summary"]
    assert summary["selected_paper_count"] == 3
    assert summary["papers_with_evidence"] == 2
    assert summary["papers_without_evidence"] == 1
    assert summary["included_evidence_count"] == 3
    assert summary["deferred_evidence_count"] == 1
    assert summary["complete"] is True
    assert summary["truncated"] is True


def test_budget_deferred_paper_status(env: Any) -> None:
    gamma = env.import_paper("gamma.txt", _body("woozle"))
    a1, a2 = _ensure_chunks(env, env.alpha, 2)[:2]
    b1 = _ensure_chunks(env, env.beta, 1)[0]
    g1 = _ensure_chunks(env, gamma, 1)[0]
    stub = StubRetrieval(
        {
            (env.alpha, QUERY): _result([_item(a1, env.alpha), _item(a2, env.alpha)]),
            (env.beta, QUERY): _result([_item(b1, env.beta)]),
            (gamma, QUERY): _result([_item(g1, gamma)]),
        }
    )
    _install(env, stub, replace(env.settings, multi_paper_total_limit=2))
    response = _post(env, document_ids=[env.alpha, env.beta, gamma])
    assert response.status_code == 200
    body = response.json()
    # Round-robin depth 0: alpha, beta fit; gamma's only candidate is
    # budget-deferred, so gamma is represented but has no evidence.
    assert [(e["label"], e["chunk_id"]) for e in body["evidence"]] == [
        ("E1", a1),
        ("E2", b1),
    ]
    gamma_row = body["papers"][2]
    assert gamma_row["status"] == "budget_deferred"
    assert gamma_row["deferred_chunk_ids"] == [g1]
    assert {d["chunk_id"] for d in body["deferred"]} == {a2, g1}


def test_per_paper_limit_applied(env: Any) -> None:
    a_ids = _ensure_chunks(env, env.alpha, 3)[:3]
    b_ids = _ensure_chunks(env, env.beta, 3)[:3]
    stub = StubRetrieval(
        {
            (env.alpha, QUERY): _result([_item(c, env.alpha) for c in a_ids]),
            (env.beta, QUERY): _result([_item(c, env.beta) for c in b_ids]),
        }
    )
    _install(env, stub)
    response = _post(env, per_paper_limit=1)
    assert response.status_code == 200
    body = response.json()
    assert [e["chunk_id"] for e in body["evidence"]] == [a_ids[0], b_ids[0]]
    assert {d["chunk_id"] for d in body["deferred"]} == {
        a_ids[1],
        a_ids[2],
        b_ids[1],
        b_ids[2],
    }
    assert all(call[2] == 1 for call in stub.calls)


def test_empty_complete_matrix(env: Any) -> None:
    stub = StubRetrieval(
        {(env.alpha, QUERY): _result([]), (env.beta, QUERY): _result([])}
    )
    _install(env, stub)
    response = _post(env)
    assert response.status_code == 200
    body = response.json()
    assert body["evidence"] == []
    assert body["deferred"] == []
    assert [p["status"] for p in body["papers"]] == ["no_evidence", "no_evidence"]
    assert body["summary"]["complete"] is True
    assert body["summary"]["truncated"] is False
    assert body["summary"]["papers_with_evidence"] == 0
    assert body["summary"]["papers_without_evidence"] == 2


def test_rebuild_required_failure_not_no_evidence(env: Any) -> None:
    a1 = _ensure_chunks(env, env.alpha, 1)[0]
    stub = StubRetrieval(
        {
            (env.alpha, QUERY): _result([_item(a1, env.alpha)]),
            (env.beta, QUERY): RetrievalRebuildRequired("config conflict"),
        }
    )
    _install(env, stub)
    response = _post(env)
    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "rebuild_required"
    errors = error["details"]["per_paper_errors"]
    assert len(errors) == 1
    assert errors[0]["document_id"] == env.beta
    assert errors[0]["code"] == "rebuild_required"
    assert errors[0]["facet_index"] == 0
    assert "evidence" not in response.json()


def test_index_unavailable_failure_propagates(env: Any) -> None:
    stub = StubRetrieval(
        {
            (env.alpha, QUERY): RetrievalIndexUnavailable("index gone"),
            (env.beta, QUERY): _result([]),
        }
    )
    _install(env, stub)
    response = _post(env)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "index_unavailable"


def test_generic_failure_is_bounded(env: Any) -> None:
    stub = StubRetrieval(
        {
            (env.alpha, QUERY): RuntimeError("/home/user/secret/path leaked"),
            (env.beta, QUERY): _result([]),
        }
    )
    _install(env, stub)
    response = _post(env)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "retrieval_unavailable"
    assert "/home" not in response.text
    assert "secret" not in response.text


def test_degraded_and_rerank_outcomes_propagate(env: Any) -> None:
    a1 = _ensure_chunks(env, env.alpha, 1)[0]
    b1 = _ensure_chunks(env, env.beta, 1)[0]
    stub = StubRetrieval(
        {
            (env.alpha, QUERY): _result(
                [_item(a1, env.alpha)],
                degraded=True,
                rerank_error="reranker unavailable: model path not configured",
            ),
            (env.beta, QUERY): _result(
                [_item(b1, env.beta, rerank_score=0.9)],
                rerank_applied=True,
                rerank_candidates=12,
            ),
        }
    )
    _install(env, stub)
    response = _post(env)
    assert response.status_code == 200
    body = response.json()
    alpha_facet = body["papers"][0]["facets"][0]
    assert alpha_facet["degraded"] is True
    assert alpha_facet["rerank_applied"] is False
    assert alpha_facet["rerank_error"]
    beta_facet = body["papers"][1]["facets"][0]
    assert beta_facet["rerank_applied"] is True
    assert beta_facet["rerank_candidates"] == 12
    by_chunk = {e["chunk_id"]: e for e in body["evidence"]}
    assert by_chunk[b1]["rerank_score"] == 0.9
    summary = body["summary"]
    assert summary["degraded"] is True
    assert summary["degraded_facet_count"] == 1
    assert summary["rerank_fallback_count"] == 1
    assert summary["rerank_applied_count"] == 1
    assert summary["complete"] is True


def test_out_of_scope_and_unknown_hits_dropped(env: Any) -> None:
    b1 = _ensure_chunks(env, env.beta, 1)[0]
    stub = StubRetrieval(
        {
            (env.alpha, QUERY): _result(
                [
                    _item(b1, env.beta),  # wrong paper scope
                    _item("ghost-chunk-id", env.alpha),  # not an active chunk
                ]
            ),
            (env.beta, QUERY): _result([]),
        }
    )
    _install(env, stub)
    response = _post(env)
    assert response.status_code == 200
    body = response.json()
    alpha_facet = body["papers"][0]["facets"][0]
    assert alpha_facet["dropped_count"] == 2
    assert alpha_facet["status"] == "no_evidence"
    assert body["evidence"] == []


def test_sequential_fanout(env: Any) -> None:
    stub = StubRetrieval(
        {
            (env.alpha, "f1"): _result([]),
            (env.alpha, "f2"): _result([]),
            (env.beta, "f1"): _result([]),
            (env.beta, "f2"): _result([]),
        }
    )
    _install(env, stub)
    response = _post(env, subquestions=["f1", "f2"])
    assert response.status_code == 200
    assert len(stub.calls) == 4
    assert stub.max_concurrent == 1


def test_deterministic_labels_across_runs(env: Any) -> None:
    a_ids = _ensure_chunks(env, env.alpha, 2)[:2]
    b1 = _ensure_chunks(env, env.beta, 1)[0]
    script = {
        (env.alpha, QUERY): _result([_item(c, env.alpha) for c in a_ids]),
        (env.beta, QUERY): _result([_item(b1, env.beta)]),
    }
    mappings = []
    for _ in range(2):
        _install(env, StubRetrieval(script))
        body = _post(env).json()
        mappings.append([(e["label"], e["chunk_id"]) for e in body["evidence"]])
    assert mappings[0] == mappings[1]
    assert mappings[0] == [("E1", a_ids[0]), ("E2", a_ids[1]), ("E3", b1)]


def test_labels_unique_beyond_e9(env: Any) -> None:
    a_ids = _ensure_chunks(env, env.alpha, 6)[:6]
    b_ids = _ensure_chunks(env, env.beta, 5)[:5]
    stub = StubRetrieval(
        {
            (env.alpha, QUERY): _result([_item(c, env.alpha) for c in a_ids]),
            (env.beta, QUERY): _result([_item(c, env.beta) for c in b_ids]),
        }
    )
    _install(
        env,
        stub,
        replace(
            env.settings,
            multi_paper_per_paper_limit=12,
            multi_paper_max_tasks=36,
        ),
    )
    response = _post(env, per_paper_limit=12)
    assert response.status_code == 200
    body = response.json()
    labels = [e["label"] for e in body["evidence"]]
    assert labels == [f"E{i}" for i in range(1, 12)]
    chunk_ids = [e["chunk_id"] for e in body["evidence"]]
    assert len(set(chunk_ids)) == 11
    # Canonical paper order: alpha's six first, then beta's five.
    assert chunk_ids == a_ids + b_ids
    assert body["evidence"][9]["document_id"] == env.beta


# ---------------------------------------------------------------------------
# Read-only guarantees and real-service wiring
# ---------------------------------------------------------------------------


def test_collection_is_read_only(env: Any) -> None:
    a1 = _ensure_chunks(env, env.alpha, 1)[0]
    stub = StubRetrieval(
        {
            (env.alpha, QUERY): _result([_item(a1, env.alpha)]),
            (env.beta, QUERY): _result([]),
        }
    )
    _install(env, stub)
    before = _counts(env.database)
    response = _post(env)
    assert response.status_code == 200
    # No chats/messages/generation requests created; authoritative
    # storage unmutated by collection.
    assert _counts(env.database) == before
    assert before["chats"] == 0
    assert before["generation_requests"] == 0


def test_real_retrieval_service_end_to_end(env: Any) -> None:
    """Real hybrid RetrievalService (fake embedder/vector index)
    scoped per paper underneath the evidence endpoint."""
    env.app.state.multi_paper_evidence_service = MultiPaperEvidenceService(
        env.database,
        env.settings,
        RetrievalService(env.database, env.settings, env.embedder, env.vector_index),
    )
    response = env.client.post(
        "/api/v1/reasoning/evidence",
        json={
            "query": "zephyrquill quixotically",
            "document_ids": [env.alpha, env.beta],
            "subquestions": ["zephyrquill", "quixotically"],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["facets"] == ["zephyrquill", "quixotically"]
    assert len(body["evidence"]) >= 2
    labels = [e["label"] for e in body["evidence"]]
    assert labels == [f"E{i}" for i in range(1, len(labels) + 1)]
    alpha_chunks = set(_chunk_ids(env, env.alpha))
    beta_chunks = set(_chunk_ids(env, env.beta))
    for entry in body["evidence"]:
        if entry["document_id"] == env.alpha:
            assert entry["chunk_id"] in alpha_chunks
        else:
            assert entry["chunk_id"] in beta_chunks
    # Each paper's own-term facet found evidence in its own paper.
    alpha_facets = body["papers"][0]["facets"]
    beta_facets = body["papers"][1]["facets"]
    assert alpha_facets[0]["status"] == "evidence_found"
    assert beta_facets[1]["status"] == "evidence_found"
    assert body["summary"]["complete"] is True

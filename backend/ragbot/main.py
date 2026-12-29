"""FastAPI composition root (Phase 1 foundation).

``create_app`` wires settings, structured logging, the consistent
error envelope, the health router, and the application lifespan.
The lifespan is the only place that initializes resources: it creates
the application-data directories, opens SQLite, and applies migrations
before serving, and releases them on shutdown. Importing this module
(with its module-level ``app`` for ``uvicorn ragbot.main:app``) performs
no filesystem or network I/O, so the backend starts with no model
bundle, Qdrant, or GPU present — readiness reports exactly that.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ragbot import __version__
from ragbot.api.chats import ChatApiError
from ragbot.api.chats import router as chats_router
from ragbot.api.documents import router as documents_router
from ragbot.api.health import router as health_router
from ragbot.api.indexing import router as indexing_router
from ragbot.api.reasoning import router as reasoning_router
from ragbot.api.runtime import router as runtime_router
from ragbot.api.search import SearchApiError
from ragbot.api.search import router as search_router
from ragbot.config import Settings
from ragbot.generation.multi_paper import MultiPaperGenerationService
from ragbot.generation.service import GenerationService
from ragbot.providers.embedding import build_embedding_provider
from ragbot.providers.llama_cpp import LlamaCppGenerationProvider
from ragbot.providers.qdrant import QdrantVectorIndex
from ragbot.providers.reranking import LocalCrossEncoderReranker
from ragbot.reasoning.evidence import (
    EvidenceCollectionError,
    MultiPaperEvidenceService,
)
from ragbot.retrieval.service import RetrievalService
from ragbot.runtime.bundle import validate_bundle
from ragbot.runtime.capabilities import LlamaCppAdapter
from ragbot.runtime.coordinator import RuntimeCoordinator
from ragbot.runtime.metrics import RuntimeMetrics
from ragbot.runtime.supervisor import (
    LaunchOptions,
    SidecarSupervisor,
    detect_cpu_threads,
)
from ragbot.runtime.telemetry import (
    NvidiaSmiGpuCollector,
    SystemTelemetryCollector,
    TelemetryService,
)
from ragbot.storage.database import Database

__all__ = ["app", "configure_logging", "create_app"]


class _JsonFormatter(logging.Formatter):
    """One JSON object per log line: timestamp, level, logger, message."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info and record.exc_info[0] is not None:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(settings: Settings) -> logging.Logger:
    """Configure the ``ragbot`` logger with JSON-to-stdout (idempotent)."""
    logger = logging.getLogger("ragbot")
    logger.setLevel(settings.log_level)
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def _error_body(
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "details": details}}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    logger = logging.getLogger("ragbot")
    database = Database(settings.resolved_database_path)
    version = database.initialize(
        files_dir=settings.resolved_files_dir,
        runtime_dir=settings.resolved_runtime_dir,
    )
    app.state.database = database
    # Phase 7A: runtime telemetry/metrics/coordination. Telemetry is
    # CPU-first and failure-tolerant; GPU inspection is opt-in (fixed
    # argv, bounded timeout) and never gates startup or readiness.
    metrics = RuntimeMetrics()
    telemetry = TelemetryService(
        SystemTelemetryCollector(),
        gpu_collector=(
            NvidiaSmiGpuCollector() if settings.runtime_gpu_inspection_enabled else None
        ),
        enabled=settings.runtime_telemetry_enabled,
        history_size=settings.runtime_telemetry_history_size,
        min_interval_seconds=settings.runtime_telemetry_interval_seconds,
    )
    generation_slots = threading.BoundedSemaphore(settings.generation_slots)
    cancel_events: dict[str, threading.Event] = {}
    cancel_lock = threading.Lock()
    # Embedded runtime: validate the app-managed bundle once, then
    # create the single sidecar supervisor + shared generation and
    # embedding providers used by every generation path and by
    # retrieval/indexing. Validation is read-only hashing; nothing
    # launches until start_background()/first request, and nothing
    # can fall back to an external model service.
    bundle_root = settings.resolved_runtime_bundle_dir
    bundle_validation = validate_bundle(bundle_root)
    manifest = bundle_validation.manifest
    cpu_threads, _cpu_source = detect_cpu_threads(settings.cpu_threads)
    launch_options = LaunchOptions(
        context_tokens=settings.num_ctx,
        batch_size=settings.llama_batch_size,
        micro_batch_size=settings.llama_micro_batch_size,
        mmap_enabled=settings.llama_mmap_enabled,
        requested_gpu_layers=0,
        cpu_threads=cpu_threads,
    )
    coordinator_ref: dict[str, RuntimeCoordinator] = {}

    def _unload_guard() -> bool:
        coordinator = coordinator_ref.get("coordinator")
        return coordinator is None or not coordinator.is_transitioning

    supervisor = SidecarSupervisor(
        executable=(
            bundle_root / manifest.generation_runtime.executable_filename
            if manifest is not None
            else bundle_root / "llama-server"
        ),
        model_path=(
            bundle_root / manifest.generation_model.filename
            if manifest is not None
            else bundle_root / "model.gguf"
        ),
        model_id=manifest.generation_model.model_id if manifest is not None else None,
        launch_options=launch_options,
        artifact_ok=bundle_validation.generation_ok,
        artifact_reasons=bundle_validation.generation.reasons,
        idle_unload_seconds=settings.llama_idle_unload_seconds,
        startup_timeout_seconds=settings.llama_startup_timeout_seconds,
        shutdown_timeout_seconds=settings.llama_shutdown_timeout_seconds,
        max_restart_attempts=settings.llama_max_restart_attempts,
        unload_guard=_unload_guard,
    )
    generation_provider = LlamaCppGenerationProvider(supervisor, settings)
    adapter = LlamaCppAdapter(
        generation_provider,
        supervisor,
        settings,
        runtime_version=(
            manifest.generation_runtime.version if manifest is not None else None
        ),
    )
    embedding_provider = build_embedding_provider(
        settings, validation=bundle_validation
    )
    coordinator = RuntimeCoordinator(
        settings,
        database,
        metrics=metrics,
        telemetry=telemetry,
        supervisor=supervisor,
        slots=generation_slots,
        cancel_events=cancel_events,
        cancel_lock=cancel_lock,
        adapter=adapter,
    )
    coordinator_ref["coordinator"] = coordinator
    app.state.embedded_supervisor = supervisor
    # Cached strict-validation result: health fallbacks consult this
    # instead of re-reading (or hash-free probing) bundle artifacts.
    app.state.embedded_bundle_validation = bundle_validation
    app.state.embedding_provider = embedding_provider
    app.state.runtime_coordinator = coordinator
    app.state.runtime_metrics = metrics
    reranker = (
        LocalCrossEncoderReranker(
            settings.reranker_model,
            model_path=settings.reranker_model_path,
            batch_size=settings.rerank_batch_size,
            concurrency=settings.rerank_concurrency,
        )
        if settings.reranker_enabled
        else None
    )
    retrieval_service = RetrievalService(
        database,
        settings,
        embedding_provider,
        QdrantVectorIndex(settings, timeout=settings.qdrant_timeout_seconds),
        reranker=reranker,
        metrics=metrics,
    )
    app.state.retrieval_service = retrieval_service
    app.state.multi_paper_evidence_service = MultiPaperEvidenceService(
        database, settings, retrieval_service, metrics=metrics
    )
    # Phase 6B: single-paper and multi-paper generation share one
    # slot semaphore and cancellation registry so the configured
    # concurrency bound and the cancel endpoint apply across modes.
    # Phase 7A: both also share the coordinator's interactive-lease
    # manager and metrics sink. Phase 7B: shared admission gate.
    generation_service = GenerationService(
        database,
        settings,
        retrieval_service,
        generation_provider,
        slots=generation_slots,
        cancel_events=cancel_events,
        cancel_lock=cancel_lock,
        metrics=metrics,
        lease_manager=coordinator.lease_manager,
        coordinator=coordinator,
    )
    app.state.multi_paper_generation_service = MultiPaperGenerationService(
        database,
        settings,
        retrieval_service,
        generation_provider,
        app.state.multi_paper_evidence_service,
        slots=generation_slots,
        cancel_events=cancel_events,
        cancel_lock=cancel_lock,
        metrics=metrics,
        lease_manager=coordinator.lease_manager,
        coordinator=coordinator,
    )
    # A previous process may have died mid-generation: its running
    # requests are interrupted (never completed) before serving.
    interrupted = generation_service.reconcile_interrupted()
    app.state.generation_service = generation_service
    # Phase 7B: restore a persisted verified profile (requested
    # options only, never an unverified profile), then start the
    # owned sidecar automatically when artifacts are valid. Model
    # startup failure is degraded, never fatal to document access.
    coordinator.restore_at_startup()
    if not bundle_validation.generation_ok:
        logger.warning(
            "embedded generation bundle blocked (%s): %s",
            bundle_validation.generation.code,
            "; ".join(bundle_validation.generation.reasons[:3]),
        )
    if not bundle_validation.embedding_ok:
        logger.warning(
            "embedded embedding bundle blocked (%s): %s",
            bundle_validation.embedding.code,
            "; ".join(bundle_validation.embedding.reasons[:3]),
        )
    supervisor.start_background()
    if interrupted:
        logger.warning(
            "startup reconciliation marked %d generation request(s) interrupted",
            interrupted,
        )
    app.state.ready = True
    logger.info(
        "backend started (sqlite database_name=%s schema_version=%s)",
        settings.resolved_database_path.name,
        version,
    )
    try:
        yield
    finally:
        supervisor.stop()
        embedding_provider.close()
        app.state.embedded_supervisor = None
        app.state.embedded_bundle_validation = None
        app.state.embedding_provider = None
        app.state.ready = False
        app.state.generation_service = None
        app.state.retrieval_service = None
        app.state.multi_paper_evidence_service = None
        app.state.multi_paper_generation_service = None
        app.state.runtime_coordinator = None
        app.state.runtime_metrics = None
        app.state.database = None
        database.close()
        logger.info("backend stopped")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application. ``settings=None`` reads the environment."""
    resolved = settings if settings is not None else Settings.from_env()
    logger = configure_logging(resolved)

    app = FastAPI(
        title="Local RAG Research Assistant",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = resolved
    app.state.database = None
    app.state.retrieval_service = None
    app.state.multi_paper_evidence_service = None
    app.state.multi_paper_generation_service = None
    app.state.generation_service = None
    app.state.runtime_coordinator = None
    app.state.runtime_metrics = None
    app.state.embedded_supervisor = None
    app.state.embedded_bundle_validation = None
    app.state.embedding_provider = None
    app.state.ready = False

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next: Any) -> Any:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code = "not_found" if exc.status_code == 404 else "http_error"
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(code, str(exc.detail)),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # exc.errors() may embed non-JSON values (e.g. ctx errors); sanitise.
        errors = json.loads(json.dumps(exc.errors(), default=str))
        return JSONResponse(
            status_code=422,
            content=_error_body(
                "validation_error",
                "request validation failed",
                details={"errors": errors},
            ),
        )

    @app.exception_handler(ChatApiError)
    async def chat_api_error_handler(
        request: Request, exc: ChatApiError
    ) -> JSONResponse:
        details = {"hint": exc.hint} if exc.hint else None
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(exc.code, exc.message, details=details),
        )

    @app.exception_handler(EvidenceCollectionError)
    async def evidence_collection_error_handler(
        request: Request, exc: EvidenceCollectionError
    ) -> JSONResponse:
        details: dict[str, Any] = {}
        if exc.hint:
            details["hint"] = exc.hint
        if exc.papers is not None:
            details["papers"] = [paper.model_dump() for paper in exc.papers]
        if exc.per_paper_errors is not None:
            details["per_paper_errors"] = [
                error.model_dump() for error in exc.per_paper_errors
            ]
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(exc.code, exc.message, details=details or None),
        )

    @app.exception_handler(SearchApiError)
    async def search_api_error_handler(
        request: Request, exc: SearchApiError
    ) -> JSONResponse:
        details = {"hint": exc.hint} if exc.hint else None
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(exc.code, exc.message, details=details),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content=_error_body("internal_error", "internal server error"),
        )

    app.include_router(health_router)
    app.include_router(documents_router)
    app.include_router(indexing_router)
    app.include_router(search_router)
    app.include_router(chats_router)
    app.include_router(reasoning_router)
    app.include_router(runtime_router)
    return app


app = create_app()

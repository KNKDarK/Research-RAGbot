"""Liveness and readiness endpoints (Phase 1).

``GET /api/v1/health`` is process liveness only: it touches no
dependency and therefore returns ``ok`` whenever the process serves
HTTP at all.

``GET /api/v1/health/ready`` reports *actual initialized* dependencies.
In Phase 1 the only initialized dependency is SQLite (database +
migrations, created by the application lifespan). Ollama and Qdrant are
reported as ``not_initialized`` — honestly unavailable in this phase —
never probed and never claimed ready before their providers are wired
into the composition root in later phases.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

__all__ = ["HealthResponse", "ReadinessResponse", "router"]

router = APIRouter(prefix="/api/v1/health", tags=["health"])


class HealthResponse(BaseModel):
    status: str


class DependencyStatus(BaseModel):
    status: str
    schema_version: int | None = None
    database_name: str | None = None


class ReadinessResponse(BaseModel):
    status: str
    dependencies: dict[str, DependencyStatus]


@router.get("", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/ready", response_model=ReadinessResponse)
def readiness(request: Request) -> JSONResponse:
    database: Any = getattr(request.app.state, "database", None)
    if database is None:
        sqlite_status = DependencyStatus(status="not_initialized")
        overall_ready = False
    else:
        info = database.health()
        sqlite_status = DependencyStatus(
            status=str(info["status"]),
            schema_version=info["schema_version"],
            database_name=info["database_name"],
        )
        overall_ready = sqlite_status.status == "ready"
    body = ReadinessResponse(
        status="ready" if overall_ready else "not_ready",
        dependencies={
            "sqlite": sqlite_status,
            # Explicitly unavailable in Phase 1 — not probed, not faked.
            "ollama": DependencyStatus(status="not_initialized"),
            "qdrant": DependencyStatus(status="not_initialized"),
        },
    )
    return JSONResponse(
        status_code=200 if overall_ready else 503,
        content=body.model_dump(),
    )

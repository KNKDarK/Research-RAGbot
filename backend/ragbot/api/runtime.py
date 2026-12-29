"""Phase 7A read-only runtime diagnostics endpoint.

``GET /api/v1/runtime`` reports bounded, content-free runtime state:
execution-mode metadata, coordination status, whether background
indexing is currently deferred behind an interactive lease, active
generation/lease counts, recent aggregate timings, the latest
telemetry snapshot (``null`` values mean unknown/unavailable — never
fabricated zeros), embedded generation-runtime lifecycle state,
and the offload control status (``not_implemented`` /
``unmanaged`` in Phase 7A).

The endpoint is strictly read-only: it never loads/unloads/pulls
models, never shells out beyond the optional bounded ``nvidia-smi``
collector, never mutates production state, and is not a prerequisite
for liveness or readiness. No paths, environment values, secrets,
raw provider responses, or document/query/answer content are exposed.
Adaptive GPU offloading transitions are **not** implemented;
manual verified profiles apply at idle request boundaries (Phase 7B).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.exceptions import HTTPException

from ragbot.runtime.coordinator import RuntimeCoordinator

router = APIRouter(prefix="/api/v1", tags=["runtime"])


def get_runtime_coordinator(request: Request) -> RuntimeCoordinator:
    coordinator = getattr(request.app.state, "runtime_coordinator", None)
    if coordinator is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "runtime diagnostics are unavailable: application lifespan "
                "has not completed"
            ),
        )
    return coordinator


@router.get("/runtime")
def get_runtime(
    coordinator: RuntimeCoordinator = Depends(get_runtime_coordinator),  # noqa: B008 - FastAPI dependency marker
) -> dict[str, object]:
    """Bounded runtime diagnostics snapshot (see module docstring)."""
    return coordinator.diagnostics()

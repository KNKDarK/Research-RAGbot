"""Standalone ingestion+indexing worker entry point (separate from FastAPI).

Usage:
    python -m ragbot.worker          # poll forever (Ctrl-C to stop)
    python -m ragbot.worker --once   # drain claimable jobs, then exit

Two durable loops share one process and one database: the parsing
worker (``queued -> parsing -> chunking -> awaiting_indexing``) and
the indexing worker (``awaiting_indexing -> embedding -> indexing ->
succeeded/ready``, Phase 3). Work exists only as SQLite job rows
under transactional leases — kill this process at any point and the
next worker resumes from the database (stale-lease recovery plus
index-activation reconciliation at startup).

With the embedded embedding provider and/or Qdrant unavailable,
parsing keeps working and
indexing defers explicitly (documents stay ``awaiting_indexing``);
the API is unaffected either way.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from ragbot.config import Settings
from ragbot.ingestion.indexing_worker import IndexingWorker
from ragbot.ingestion.worker import build_worker
from ragbot.runtime.leases import LeaseBackgroundGate
from ragbot.runtime.metrics import RuntimeMetrics
from ragbot.storage.runtime_leases import RuntimeLeaseRepository

logger = logging.getLogger("ragbot.worker")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragbot.worker")
    parser.add_argument(
        "--once",
        action="store_true",
        help="process all currently claimable jobs, then exit",
    )
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stdout,
    )
    parse_worker = build_worker(settings)
    # Share the parsing worker's initialized Database handle.
    # Phase 7A: SQLite-backed background gate so indexing defers new
    # embedding batches cross-process while a foreground generation
    # (API process) holds an interactive lease.
    worker_metrics = RuntimeMetrics()
    index_worker = IndexingWorker(
        parse_worker.database,
        settings,
        background_gate=LeaseBackgroundGate(
            RuntimeLeaseRepository(parse_worker.database), worker_metrics
        ),
        metrics=worker_metrics,
    )
    recovered = parse_worker.recover_stale_jobs()
    if recovered:
        logger.warning("recovered %s stale job(s) at startup", len(recovered))
    reconciled = index_worker.reconcile()
    if reconciled.get("actions"):
        logger.warning("index reconciliation: %s", reconciled["actions"])

    if args.once:
        total = 0
        while True:
            parsed = parse_worker.run_until_idle()
            indexed = index_worker.run_until_idle()
            total += parsed + indexed
            if parsed == 0 and indexed == 0:
                break
        logger.info("processed %s job(s); exiting (--once)", total)
        return 0

    logger.info("worker starting (parsing + indexing loops)")
    try:
        while True:
            did_work = parse_worker.process_one()
            did_work = index_worker.process_one() or did_work
            if not did_work:
                time.sleep(
                    min(
                        settings.ingestion_poll_interval_seconds,
                        settings.indexing_poll_interval_seconds,
                    )
                )
    except KeyboardInterrupt:
        logger.info("worker stopped by operator")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

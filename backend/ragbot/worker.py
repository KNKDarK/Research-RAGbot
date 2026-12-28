"""Standalone ingestion worker entry point (separate from FastAPI).

Usage:
    python -m ragbot.worker          # poll forever (Ctrl-C to stop)
    python -m ragbot.worker --once   # drain claimable jobs, then exit

Startup recovers stale leases, then processes durable SQLite jobs.
No job is ever held only in memory: kill this process at any point and
the next worker resumes from the database (see lease recovery).
"""

from __future__ import annotations

import argparse
import logging
import sys

from ragbot.config import Settings
from ragbot.ingestion.worker import build_worker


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
    worker = build_worker(settings)
    recovered = worker.recover_stale_jobs()
    if recovered:
        logging.getLogger("ragbot.worker").warning(
            "recovered %s stale job(s) at startup", len(recovered)
        )
    if args.once:
        processed = worker.run_until_idle()
        logging.getLogger("ragbot.worker").info(
            "processed %s job(s); exiting (--once)", processed
        )
        return 0
    try:
        worker.run_forever()
    except KeyboardInterrupt:
        logging.getLogger("ragbot.worker").info("worker stopped by operator")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

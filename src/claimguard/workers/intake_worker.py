"""Stage 1 queue consumer: moves claims from PENDING to QUEUED_FOR_PROCESSING."""

import asyncio
import contextlib
import json
import logging
import signal
import sys
import tempfile
from pathlib import Path
from uuid import UUID

import asyncpg

from claimguard import db
from claimguard.config import Settings
from claimguard.redis_client import RedisClient

logger = logging.getLogger("claimguard.worker")

HEARTBEAT = Path(tempfile.gettempdir()) / "claimguard-worker.heartbeat"
POLL_SECONDS = 5


def _log(level: int, event: str, **fields: object) -> None:
    logger.log(level, json.dumps({"event": event, **fields}, default=str))


async def process_one(
    pool: asyncpg.Pool, redis: RedisClient, *, timeout_seconds: int = POLL_SECONDS
) -> bool:
    """Handle at most one job. Returns False if the queue stayed empty."""
    raw = await redis.dequeue_claim(timeout_seconds)
    if raw is None:
        return False
    try:
        claim_id = UUID(raw)
    except ValueError:
        _log(logging.ERROR, "invalid_job_dropped")
        return True
    changed = await db.mark_queued_for_processing(pool, claim_id)
    _log(logging.INFO, "claim_queued" if changed else "job_skipped", claim_id=claim_id)
    return True


async def requeue_stale(pool: asyncpg.Pool, redis: RedisClient, older_than_seconds: int) -> int:
    """Re-enqueue PENDING claims whose job was lost, e.g. in a crash after the DB commit."""
    stale = await db.find_stale_pending(pool, older_than_seconds)
    for claim_id in stale:
        await redis.enqueue_claim(claim_id)
    if stale:
        _log(logging.WARNING, "stale_claims_requeued", count=len(stale))
    return len(stale)


async def run(settings: Settings) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):  # Windows
            loop.add_signal_handler(sig, stop.set)

    pool = await db.create_pool(settings.database_url)
    redis = RedisClient(settings)
    _log(logging.INFO, "worker_started")
    try:
        while not stop.is_set():
            try:
                # Sweep only when idle, so a backlog is never enqueued twice.
                if not await process_one(pool, redis):
                    await requeue_stale(pool, redis, settings.stale_pending_seconds)
                HEARTBEAT.touch()
            except Exception as exc:
                # A job popped before the failure stays PENDING and is recovered by the sweep.
                _log(logging.ERROR, "worker_error", error=type(exc).__name__)
                await asyncio.sleep(2)
    finally:
        await redis.close()
        await pool.close()
        _log(logging.INFO, "worker_stopped")


def main() -> None:
    settings = Settings()  # type: ignore[call-arg]
    logging.basicConfig(stream=sys.stdout, level=settings.log_level.upper(), format="%(message)s")
    asyncio.run(run(settings))


if __name__ == "__main__":
    main()

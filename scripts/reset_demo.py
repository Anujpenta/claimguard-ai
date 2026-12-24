"""Delete every local claim and load the ten demo claims again.

Usage: docker compose exec worker python scripts/reset_demo.py [--yes]

This is deliberately a command and not a button: it erases audit history, which the application
itself can never do. It works only where AUTO_SEED_DEMO=true marks the installation as a demo.
"""

import asyncio
import shutil
import sys
from uuid import UUID

import asyncpg
import seed_demo

from claimguard.config import Settings
from claimguard.redis_client import RedisClient

APPEND_ONLY = ("audit_events", "human_decisions")


async def wipe(settings: Settings) -> int:
    redis = RedisClient(settings)
    conn = await asyncpg.connect(settings.database_url)
    try:
        await redis.redis.delete(redis.queue_key)
        async with conn.transaction():
            count = int(await conn.fetchval("SELECT count(*) FROM claims"))
            # Only the table owner can do this, and only for the length of this transaction.
            for table in APPEND_ONLY:
                await conn.execute(f"ALTER TABLE {table} DISABLE TRIGGER USER")
            await conn.execute("TRUNCATE claims RESTART IDENTITY CASCADE")
            for table in APPEND_ONLY:
                await conn.execute(f"ALTER TABLE {table} ENABLE TRIGGER USER")
        # Otherwise a repeated Idempotency-Key would look for a claim that is gone.
        async for key in redis.redis.scan_iter(f"{settings.redis_key_prefix}:*"):
            await redis.redis.delete(key)
    finally:
        await conn.close()
        await redis.close()
    return count


def remove_uploads(settings: Settings) -> None:
    """Delete the per-claim upload folders, and nothing else."""
    if not settings.storage_root.is_dir():
        return
    for path in settings.storage_root.iterdir():
        try:
            UUID(path.name)
        except ValueError:
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)


def main() -> int:
    settings = Settings()  # type: ignore[call-arg]
    if not settings.auto_seed_demo:
        sys.exit("Refusing: AUTO_SEED_DEMO is not true, so this may not be a demo database.")
    if settings.gemini_provider == "gemini":
        sys.exit("Refusing: with GEMINI_PROVIDER=gemini, seeding makes billable calls. Use replay.")
    if "--yes" not in sys.argv:
        answer = input("This deletes ALL claims, decisions and audit history. Type RESET: ")
        if answer.strip() != "RESET":
            sys.exit("Nothing was changed.")
    print(f"Deleted {asyncio.run(wipe(settings))} claims.")
    remove_uploads(settings)
    return seed_demo.main()


if __name__ == "__main__":
    sys.exit(main())

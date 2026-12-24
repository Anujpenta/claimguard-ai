"""Fixtures for tests that run against the Compose PostgreSQL and Redis.

Tests use their own `claimguard_test` database and a random Redis key prefix, so they never
touch development data and the Compose worker never sees their jobs.
"""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import asyncpg
import httpx
import pytest

from claimguard.api.main import create_app
from claimguard.config import Settings
from claimguard.redis_client import RedisClient

ROOT = Path(__file__).resolve().parents[1]
TEST_DB = "claimguard_test"


@dataclass
class Stack:
    client: httpx.AsyncClient
    pool: asyncpg.Pool
    redis: RedisClient


StackFactory = Callable[..., AbstractAsyncContextManager[Stack]]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="session")
def base_settings() -> Settings:
    """Settings pointing at a freshly created test database."""
    settings = Settings(_env_file=(ROOT / ".env.example", ROOT / ".env"))  # type: ignore[call-arg]
    test_url = urlunsplit(urlsplit(settings.database_url)._replace(path=f"/{TEST_DB}"))

    async def recreate() -> None:
        admin = await asyncpg.connect(settings.database_url, timeout=10)
        try:
            await admin.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
            await admin.execute(f"CREATE DATABASE {TEST_DB}")
        finally:
            await admin.close()
        conn = await asyncpg.connect(test_url, timeout=10)
        try:
            await conn.execute((ROOT / "infra" / "init.sql").read_text(encoding="utf-8"))
        finally:
            await conn.close()

    asyncio.run(recreate())
    # Always the fake provider, even if .env enables live calls.
    return settings.model_copy(update={"database_url": test_url, "gemini_provider": "fake"})


@pytest.fixture
def make_stack(base_settings: Settings) -> StackFactory:
    """Build an in-process app with its own Redis namespace and optional overrides."""

    @asynccontextmanager
    async def build(**overrides: object) -> AsyncIterator[Stack]:
        prefix = f"claimguard-test:{uuid4()}"
        settings = base_settings.model_copy(update={"redis_key_prefix": prefix, **overrides})
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            redis: RedisClient = app.state.redis
            transport = httpx.ASGITransport(app=app)
            try:
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    yield Stack(client, app.state.pool, redis)
            finally:
                async for key in redis.redis.scan_iter(f"{prefix}:*"):
                    await redis.redis.delete(key)

    return build


@pytest.fixture
async def stack(make_stack: StackFactory) -> AsyncIterator[Stack]:
    async with make_stack(rate_limit_capacity=100) as built:
        yield built

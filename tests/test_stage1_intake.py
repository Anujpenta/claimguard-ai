"""Stage 1 acceptance tests: intake, idempotency, rate limiting and the worker stub."""

import asyncio
from typing import Any
from uuid import uuid4

import asyncpg
import pytest
from conftest import Stack, StackFactory

from claimguard.workers.intake_worker import process_one, requeue_stale

pytestmark = pytest.mark.anyio


def payload(**overrides: Any) -> dict[str, Any]:
    return {
        "policy_id": "POL-1001",
        "claim_type": "HEALTH",
        "incident_date": "2026-01-15",
        "claimed_amount": 1250.50,
        "narrative": "Outpatient treatment after a fall.",
        "attachment_refs": ["bills/inv-001.pdf"],
        **overrides,
    }


def key() -> dict[str, str]:
    return {"Idempotency-Key": str(uuid4())}


async def count_claims(stack: Stack, headers: dict[str, str]) -> int:
    return await stack.pool.fetchval(
        "SELECT count(*) FROM claims WHERE idempotency_key = $1", headers["Idempotency-Key"]
    )


async def test_health_reports_all_dependencies(stack: Stack) -> None:
    response = await stack.client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "postgres": "ok", "pgvector": "ok", "redis": "ok"}


async def test_valid_claim_is_persisted_audited_and_enqueued(stack: Stack) -> None:
    headers = key() | {"X-Request-ID": "req-stage1"}
    response = await stack.client.post("/claims", json=payload(), headers=headers)

    assert response.status_code == 202
    assert response.headers["X-Request-ID"] == "req-stage1"
    assert "X-Idempotent-Replay" not in response.headers
    claim_id = response.json()["claim_id"]
    row = await stack.pool.fetchrow("SELECT * FROM claims WHERE claim_id = $1", claim_id)
    assert row["status"] == "PENDING"
    assert str(row["claimed_amount"]) == "1250.50"
    assert row["attachment_refs"] == ["bills/inv-001.pdf"]
    events = await stack.pool.fetch("SELECT * FROM audit_events WHERE claim_id = $1", claim_id)
    assert [(e["event_type"], e["request_id"]) for e in events] == [
        ("CLAIM_RECEIVED", "req-stage1")
    ]
    assert await stack.redis.redis.lrange(stack.redis.queue_key, 0, -1) == [claim_id]


@pytest.mark.parametrize("headers", [{}, {"Idempotency-Key": "   "}])
async def test_missing_or_blank_idempotency_key_is_rejected(
    stack: Stack, headers: dict[str, str]
) -> None:
    response = await stack.client.post("/claims", json=payload(), headers=headers)
    assert response.status_code == 400
    assert await stack.redis.queue_length() == 0


async def test_identical_retry_replays_original_claim(stack: Stack) -> None:
    headers = key()
    first = await stack.client.post("/claims", json=payload(), headers=headers)
    second = await stack.client.post("/claims", json=payload(), headers=headers)

    assert first.status_code == second.status_code == 202
    assert second.json() == first.json()
    assert second.headers["X-Idempotent-Replay"] == "true"
    assert await count_claims(stack, headers) == 1
    assert await stack.redis.queue_length() == 1


async def test_key_reuse_with_different_payload_conflicts(stack: Stack) -> None:
    headers = key()
    await stack.client.post("/claims", json=payload(), headers=headers)
    changed = payload(claimed_amount=9999)
    assert (await stack.client.post("/claims", json=changed, headers=headers)).status_code == 409

    # The database must still catch it if Redis has lost the key.
    async for lock in stack.redis.redis.scan_iter("claimguard-test:*:idempotency:*"):
        await stack.redis.redis.delete(lock)
    assert (await stack.client.post("/claims", json=changed, headers=headers)).status_code == 409
    assert await count_claims(stack, headers) == 1
    assert await stack.redis.queue_length() == 1


async def test_burst_is_rate_limited_per_client(make_stack: StackFactory) -> None:
    # A very slow refill keeps the outcome independent of how fast the test runs.
    async with make_stack(rate_limit_capacity=3, rate_limit_refill_per_sec=0.01) as stack:
        client_a = {"X-Client-ID": "client-a"}
        responses = [
            await stack.client.post("/claims", json=payload(), headers=key() | client_a)
            for _ in range(4)
        ]
        assert [r.status_code for r in responses] == [202, 202, 202, 429]
        assert 1 <= int(responses[-1].headers["Retry-After"]) <= 100
        assert await stack.redis.queue_length() == 3

        other = await stack.client.post(
            "/claims", json=payload(), headers=key() | {"X-Client-ID": "client-b"}
        )
        assert other.status_code == 202


async def test_get_claim_returns_metadata_and_audit_trail(stack: Stack) -> None:
    created = await stack.client.post("/claims", json=payload(), headers=key())
    claim_id = created.json()["claim_id"]

    response = await stack.client.get(f"/claims/{claim_id}")
    assert response.status_code == 200
    body = response.json()
    assert (body["claim_id"], body["policy_id"], body["status"]) == (
        claim_id,
        "POL-1001",
        "PENDING",
    )
    assert [e["event_type"] for e in body["audit_events"]] == ["CLAIM_RECEIVED"]
    assert "narrative" not in body

    assert (await stack.client.get(f"/claims/{uuid4()}")).status_code == 404


async def test_worker_step_queues_claim_for_processing(stack: Stack) -> None:
    created = await stack.client.post(
        "/claims", json=payload(), headers=key() | {"X-Request-ID": "req-worker"}
    )
    claim_id = created.json()["claim_id"]

    assert await process_one(stack.pool, stack.redis, timeout_seconds=1) is True

    body = (await stack.client.get(f"/claims/{claim_id}")).json()
    assert body["status"] == "QUEUED_FOR_PROCESSING"
    assert [e["event_type"] for e in body["audit_events"]] == ["CLAIM_RECEIVED", "STATUS_CHANGED"]
    assert {e["request_id"] for e in body["audit_events"]} == {"req-worker"}
    assert await stack.redis.queue_length() == 0


# --- Beyond the eight required cases: guarantees that are easy to break silently. ---


async def test_concurrent_duplicates_create_one_claim(stack: Stack) -> None:
    headers = key()
    responses = await asyncio.gather(
        *(stack.client.post("/claims", json=payload(), headers=headers) for _ in range(10))
    )
    assert {r.status_code for r in responses} == {202}
    assert len({r.json()["claim_id"] for r in responses}) == 1
    assert sum("X-Idempotent-Replay" not in r.headers for r in responses) == 1
    assert await count_claims(stack, headers) == 1
    assert await stack.redis.queue_length() == 1


async def test_lost_job_is_recovered_and_redelivery_is_harmless(stack: Stack) -> None:
    created = await stack.client.post("/claims", json=payload(), headers=key())
    claim_id = created.json()["claim_id"]
    await stack.redis.redis.delete(stack.redis.queue_key)

    assert await requeue_stale(stack.pool, stack.redis, 0) >= 1
    await stack.redis.redis.lpush(stack.redis.queue_key, claim_id)
    while await stack.redis.queue_length():
        await process_one(stack.pool, stack.redis, timeout_seconds=1)

    body = (await stack.client.get(f"/claims/{claim_id}")).json()
    assert [e["event_type"] for e in body["audit_events"]] == ["CLAIM_RECEIVED", "STATUS_CHANGED"]


@pytest.mark.parametrize(
    "statement",
    ["UPDATE audit_events SET stage = 'X'", "DELETE FROM audit_events", "DELETE FROM claims"],
)
async def test_audit_events_are_append_only(stack: Stack, statement: str) -> None:
    await stack.client.post("/claims", json=payload(), headers=key())
    with pytest.raises(asyncpg.RaiseError, match="append-only"):
        await stack.pool.execute(statement)


async def test_validation_errors_do_not_echo_claim_data(stack: Stack) -> None:
    bad = payload(narrative="secret\x00diagnosis", claimed_amount=-5)
    response = await stack.client.post("/claims", json=bad, headers=key())
    assert response.status_code == 422
    assert "secret" not in response.text

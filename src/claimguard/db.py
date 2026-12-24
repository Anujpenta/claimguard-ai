"""PostgreSQL access: connection pool, health check and claim queries."""

import json
from typing import Any
from uuid import UUID

import asyncpg
from asyncpg.pool import PoolConnectionProxy

from claimguard.api.schemas import ClaimCreate


async def _init_connection(conn: asyncpg.Connection) -> None:
    await conn.set_type_codec(
        "jsonb", encoder=json.dumps, decoder=json.loads, schema="pg_catalog"
    )


async def create_pool(database_url: str) -> asyncpg.Pool:
    return await asyncpg.create_pool(
        database_url, min_size=1, max_size=10, command_timeout=10, init=_init_connection
    )


async def check_health(pool: asyncpg.Pool) -> tuple[bool, bool]:
    """Return (postgres reachable, pgvector installed)."""
    try:
        async with pool.acquire(timeout=3) as conn:
            await conn.fetchval("SELECT 1")
            has_vector = await conn.fetchval(
                "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
            )
            return True, bool(has_vector)
    except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError):
        return False, False


async def insert_claim(
    pool: asyncpg.Pool,
    *,
    claim_id: UUID,
    idempotency_key: str,
    request_hash: str,
    request_id: str,
    claim: ClaimCreate,
) -> asyncpg.Record | None:
    """Store a PENDING claim and its first audit event in one transaction.

    Returns None when the idempotency key already exists.
    """
    async with pool.acquire() as conn, conn.transaction():
        row = await conn.fetchrow(
            """
            INSERT INTO claims (claim_id, idempotency_key, request_hash, policy_id, claim_type,
                                incident_date, claimed_amount, narrative, attachment_refs)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            ON CONFLICT (idempotency_key) DO NOTHING
            RETURNING claim_id, request_hash, created_at
            """,
            claim_id,
            idempotency_key,
            request_hash,
            claim.policy_id,
            claim.claim_type,
            claim.incident_date,
            claim.claimed_amount,
            claim.narrative,
            claim.attachment_refs,
        )
        if row is not None:
            await _append_audit(
                conn,
                claim_id=claim_id,
                request_id=request_id,
                stage="INTAKE",
                event_type="CLAIM_RECEIVED",
                details={
                    "status": "PENDING",
                    "request_hash": request_hash,
                    "attachment_count": len(claim.attachment_refs),
                },
            )
        return row


async def find_by_idempotency_key(pool: asyncpg.Pool, key: str) -> asyncpg.Record | None:
    return await pool.fetchrow(
        "SELECT claim_id, request_hash, created_at FROM claims WHERE idempotency_key = $1", key
    )


async def get_claim(
    pool: asyncpg.Pool, claim_id: UUID
) -> tuple[asyncpg.Record, list[asyncpg.Record]] | None:
    """Return claim metadata and audit events. The raw narrative is deliberately excluded."""
    async with pool.acquire() as conn:
        claim = await conn.fetchrow(
            """
            SELECT claim_id, policy_id, claim_type, incident_date, claimed_amount, status,
                   created_at, updated_at
            FROM claims WHERE claim_id = $1
            """,
            claim_id,
        )
        if claim is None:
            return None
        events = await conn.fetch(
            """
            SELECT event_id, request_id, stage, event_type, details, created_at
            FROM audit_events WHERE claim_id = $1 ORDER BY created_at, event_id
            """,
            claim_id,
        )
        return claim, events


async def mark_queued_for_processing(pool: asyncpg.Pool, claim_id: UUID) -> bool:
    """Move PENDING to QUEUED_FOR_PROCESSING. Returns False if there was nothing to do.

    The status guard makes repeated delivery of the same job harmless.
    """
    async with pool.acquire() as conn, conn.transaction():
        updated = await conn.fetchval(
            """
            UPDATE claims SET status = 'QUEUED_FOR_PROCESSING', updated_at = NOW()
            WHERE claim_id = $1 AND status = 'PENDING'
            RETURNING claim_id
            """,
            claim_id,
        )
        if updated is None:
            return False
        # Carry the intake request ID forward so one ID traces the claim across stages.
        request_id = await conn.fetchval(
            "SELECT request_id FROM audit_events WHERE claim_id = $1 ORDER BY event_id LIMIT 1",
            claim_id,
        )
        await _append_audit(
            conn,
            claim_id=claim_id,
            request_id=request_id or "unknown",
            stage="INTAKE_WORKER",
            event_type="STATUS_CHANGED",
            details={"from": "PENDING", "to": "QUEUED_FOR_PROCESSING"},
        )
        return True


async def find_stale_pending(pool: asyncpg.Pool, older_than_seconds: int) -> list[UUID]:
    rows = await pool.fetch(
        """
        SELECT claim_id FROM claims
        WHERE status = 'PENDING' AND created_at <= NOW() - make_interval(secs => $1)
        ORDER BY created_at LIMIT 100
        """,
        float(older_than_seconds),
    )
    return [row["claim_id"] for row in rows]


async def _append_audit(
    conn: PoolConnectionProxy,
    *,
    claim_id: UUID,
    request_id: str,
    stage: str,
    event_type: str,
    details: dict[str, Any],
) -> None:
    await conn.execute(
        """
        INSERT INTO audit_events (claim_id, request_id, stage, event_type, details)
        VALUES ($1, $2, $3, $4, $5)
        """,
        claim_id,
        request_id,
        stage,
        event_type,
        details,
    )

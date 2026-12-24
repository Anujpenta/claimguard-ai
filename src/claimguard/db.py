"""PostgreSQL access: connection pool, health check and claim queries."""

import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import asyncpg
from asyncpg.pool import PoolConnectionProxy

from claimguard.api.schemas import ClaimCreate
from claimguard.storage import StoredFile

NARRATIVE_MOVED = "[REDACTED_MOVED_TO_VAULT]"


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
                                incident_date, claimed_amount, narrative, attachment_refs,
                                claimant_name)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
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
            claim.claimant_name,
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
) -> (
    tuple[asyncpg.Record, list[asyncpg.Record], list[asyncpg.Record], asyncpg.Record | None] | None
):
    """Return claim metadata, attachments, audit events and the latest run, never raw text."""
    async with pool.acquire() as conn:
        claim = await conn.fetchrow(
            """
            SELECT claim_id, policy_id, claim_type, incident_date, claimed_amount, status,
                   redacted_narrative, redaction_summary, created_at, updated_at, submitted_at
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
        attachments = await conn.fetch(
            """
            SELECT attachment_id, filename, content_type, sha256, ocr_engine, created_at
            FROM claim_attachments WHERE claim_id = $1 ORDER BY created_at, attachment_id
            """,
            claim_id,
        )
        latest_run = await conn.fetchrow(
            """
            SELECT r.run_id, r.verdict, r.confidence, r.cited_clause_ids, r.evidence_sufficient,
                   r.raw_response_redacted ->> 'rationale' AS rationale, r.model_name,
                   r.prompt_version, r.latency_ms, r.input_tokens, r.output_tokens,
                   r.estimated_cost_usd, r.created_at
            FROM claims c JOIN adjudication_runs r ON r.run_id = c.latest_run_id
            WHERE c.claim_id = $1
            """,
            claim_id,
        )
        return claim, attachments, events, latest_run


async def claim_exists(pool: asyncpg.Pool, claim_id: UUID) -> bool:
    return bool(
        await pool.fetchval("SELECT EXISTS (SELECT 1 FROM claims WHERE claim_id = $1)", claim_id)
    )


async def insert_attachment(
    pool: asyncpg.Pool, *, claim_id: UUID, stored: StoredFile, size: int, request_id: str
) -> tuple[asyncpg.Record, bool]:
    """Record an upload. Returns (attachment, created); a repeat upload is not created again."""
    columns = "attachment_id, filename, content_type, sha256, ocr_engine, created_at"
    async with pool.acquire() as conn, conn.transaction():
        row = await conn.fetchrow(
            f"""
            INSERT INTO claim_attachments
                (attachment_id, claim_id, filename, content_type, sha256, storage_uri)
            VALUES ($1, $2, $3, $4, $5, $6)
            ON CONFLICT (claim_id, sha256) DO NOTHING
            RETURNING {columns}
            """,
            uuid4(),
            claim_id,
            stored.filename,
            stored.content_type,
            stored.sha256,
            stored.storage_uri,
        )
        if row is None:
            existing = await conn.fetchrow(
                f"SELECT {columns} FROM claim_attachments WHERE claim_id = $1 AND sha256 = $2",
                claim_id,
                stored.sha256,
            )
            assert existing is not None
            return existing, False
        await _append_audit(
            conn,
            claim_id=claim_id,
            request_id=request_id,
            stage="INTAKE",
            event_type="ATTACHMENT_RECEIVED",
            details={
                "attachment_id": str(row["attachment_id"]),
                "content_type": stored.content_type,
                "sha256": stored.sha256,
                "bytes": size,
            },
        )
        return row, True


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
        await _append_audit(
            conn,
            claim_id=claim_id,
            request_id=await _intake_request_id(conn, claim_id),
            stage="INTAKE_WORKER",
            event_type="STATUS_CHANGED",
            details={"from": "PENDING", "to": "QUEUED_FOR_PROCESSING"},
        )
        return True


@asynccontextmanager
async def try_claim_lock(
    pool: asyncpg.Pool, claim_id: UUID
) -> AsyncIterator[PoolConnectionProxy | None]:
    """Open a transaction holding the claim's processing lock, or yield None if it is taken.

    An advisory lock rather than a row lock, so uploads are not blocked while OCR runs.
    """
    async with pool.acquire() as conn, conn.transaction():
        locked = await conn.fetchval(
            "SELECT pg_try_advisory_xact_lock(hashtextextended($1, 0))", str(claim_id)
        )
        yield conn if locked else None


async def load_for_redaction(
    conn: PoolConnectionProxy, claim_id: UUID
) -> tuple[asyncpg.Record, list[asyncpg.Record], list[asyncpg.Record]] | None:
    """Return (claim, attachments, vaulted raw texts), or None if nothing needs processing."""
    claim = await conn.fetchrow(
        "SELECT narrative, claimant_name, pii_vaulted_at, status FROM claims WHERE claim_id = $1",
        claim_id,
    )
    # A claim in redaction review waits until it is resubmitted.
    if claim is None or claim["status"] == "NEEDS_REDACTION_REVIEW":
        return None
    attachments = await conn.fetch(
        """
        SELECT attachment_id, content_type, storage_uri, ocr_engine
        FROM claim_attachments WHERE claim_id = $1 ORDER BY created_at, attachment_id
        """,
        claim_id,
    )
    if claim["pii_vaulted_at"] and all(a["ocr_engine"] for a in attachments):
        return None
    raw_texts = await conn.fetch(
        """
        SELECT scope, token, encrypted_value FROM pii_vault
        WHERE claim_id = $1 AND entity_type = 'RAW_TEXT'
        """,
        claim_id,
    )
    return claim, attachments, raw_texts


@dataclass(frozen=True)
class VaultEntry:
    scope: str
    token: str
    entity_type: str
    value_hash: str
    encrypted_value: str


@dataclass(frozen=True)
class RedactionPlan:
    vault_entries: list[VaultEntry]
    redacted_narrative: str
    # attachment_id -> (redacted text or None, engine)
    attachments: dict[UUID, tuple[str | None, str]]
    summary: dict[str, Any]
    audit_details: dict[str, Any]


async def save_redaction(conn: PoolConnectionProxy, claim_id: UUID, plan: RedactionPlan) -> None:
    """Vault the raw values and replace them with redacted text. Call inside try_claim_lock."""
    await conn.executemany(
        """
        INSERT INTO pii_vault (claim_id, scope, token, entity_type, value_hash, encrypted_value)
        VALUES ($1, $2, $3, $4, $5, $6)
        ON CONFLICT (claim_id, scope, token) DO NOTHING
        """,
        [
            (claim_id, e.scope, e.token, e.entity_type, e.value_hash, e.encrypted_value)
            for e in plan.vault_entries
        ],
    )
    await conn.executemany(
        """
        UPDATE claim_attachments SET extracted_text_redacted = $2, ocr_engine = $3
        WHERE attachment_id = $1
        """,
        [(key, text, engine) for key, (text, engine) in plan.attachments.items()],
    )
    await conn.execute(
        """
        UPDATE claims
        SET narrative = $2, claimant_name = NULL, redacted_narrative = $3, redaction_summary = $4,
            pii_vaulted_at = NOW(), updated_at = NOW()
        WHERE claim_id = $1
        """,
        claim_id,
        NARRATIVE_MOVED,
        plan.redacted_narrative,
        plan.summary,
    )
    await _append_audit(
        conn,
        claim_id=claim_id,
        request_id=await _intake_request_id(conn, claim_id),
        stage="redaction",
        event_type="PII_REDACTED",
        details=plan.audit_details,
    )


async def save_redaction_failure(conn: PoolConnectionProxy, claim_id: UUID, reason: str) -> None:
    await _set_status(conn, claim_id, "NEEDS_REDACTION_REVIEW")
    await _append_audit(
        conn,
        claim_id=claim_id,
        request_id=await _intake_request_id(conn, claim_id),
        stage="redaction",
        event_type="REDACTION_FAILED",
        details={"error": reason, "status": "NEEDS_REDACTION_REVIEW"},
    )


@dataclass(frozen=True)
class Submission:
    # "accepted", "in_progress", "already_decided", "unknown_policy" or "not_found"
    outcome: str
    submitted_at: datetime | None = None


async def submit_claim(
    pool: asyncpg.Pool, claim_id: UUID, *, rerun: bool, request_id: str
) -> Submission:
    """Mark a claim ready for adjudication, if its policy is known and it is not decided yet."""
    async with pool.acquire() as conn, conn.transaction():
        # NO KEY UPDATE serialises submits without blocking uploads to the same claim.
        claim = await conn.fetchrow(
            """
            SELECT status, submitted_at, policy_id FROM claims
            WHERE claim_id = $1 FOR NO KEY UPDATE
            """,
            claim_id,
        )
        if claim is None:
            return Submission("not_found")
        if claim["status"] == "SUBMITTED":
            return Submission("in_progress", claim["submitted_at"])
        if claim["status"] not in ("PENDING", "QUEUED_FOR_PROCESSING") and not rerun:
            return Submission("already_decided", claim["submitted_at"])
        if not await conn.fetchval(
            "SELECT EXISTS (SELECT 1 FROM policies WHERE policy_id = $1 AND status = 'ACTIVE')",
            claim["policy_id"],
        ):
            return Submission("unknown_policy")
        submitted_at = await conn.fetchval(
            """
            UPDATE claims SET status = 'SUBMITTED', submitted_at = NOW(), updated_at = NOW()
            WHERE claim_id = $1 RETURNING submitted_at
            """,
            claim_id,
        )
        await _append_audit(
            conn,
            claim_id=claim_id,
            request_id=request_id,
            stage="adjudication",
            event_type="CLAIM_SUBMITTED",
            details={"from": claim["status"], "to": "SUBMITTED", "rerun": rerun},
        )
        return Submission("accepted", submitted_at)


@dataclass(frozen=True)
class AdjudicationWork:
    claim: asyncpg.Record
    policy: asyncpg.Record | None
    attachments: list[asyncpg.Record]
    vault_values: list[asyncpg.Record]


async def load_for_adjudication(
    conn: PoolConnectionProxy, claim_id: UUID
) -> AdjudicationWork | None:
    """Load a submitted, fully redacted claim, or None if it is not ready.

    Selects no raw column: the vault rows are encrypted and used only to check outgoing text.
    """
    claim = await conn.fetchrow(
        """
        SELECT policy_id, claim_type, incident_date, claimed_amount, redacted_narrative
        FROM claims c
        WHERE claim_id = $1 AND status = 'SUBMITTED' AND pii_vaulted_at IS NOT NULL
          AND NOT EXISTS (SELECT 1 FROM claim_attachments a
                          WHERE a.claim_id = c.claim_id AND a.ocr_engine IS NULL)
        """,
        claim_id,
    )
    if claim is None:
        return None
    policy = await conn.fetchrow(
        """
        SELECT policy_id, product_type, version, effective_from, effective_to, title
        FROM policies WHERE policy_id = $1 AND status = 'ACTIVE'
        """,
        claim["policy_id"],
    )
    attachments = await conn.fetch(
        """
        SELECT ocr_engine, extracted_text_redacted FROM claim_attachments
        WHERE claim_id = $1 ORDER BY created_at, attachment_id
        """,
        claim_id,
    )
    vault_values = await conn.fetch(
        """
        SELECT scope, token, entity_type, encrypted_value FROM pii_vault
        WHERE claim_id = $1 AND entity_type <> 'RAW_TEXT'
        """,
        claim_id,
    )
    return AdjudicationWork(claim, policy, attachments, vault_values)


@dataclass(frozen=True)
class AdjudicationRun:
    run_id: UUID
    policy_id: str
    model_name: str
    prompt_version: str
    verdict: str
    confidence: float
    cited_clause_ids: Sequence[str]
    retrieved_chunk_ids: Sequence[UUID]
    evidence_sufficient: bool
    latency_ms: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    raw_response_redacted: dict[str, Any]


async def save_adjudication(
    conn: PoolConnectionProxy,
    claim_id: UUID,
    *,
    status: str,
    event_type: str,
    details: dict[str, Any],
    run: AdjudicationRun | None,
) -> None:
    """Record the outcome. Call inside try_claim_lock."""
    # The ID of the submit request that led to this outcome.
    request_id = str(
        await conn.fetchval(
            """
            SELECT request_id FROM audit_events
            WHERE claim_id = $1 AND event_type = 'CLAIM_SUBMITTED'
            ORDER BY event_id DESC LIMIT 1
            """,
            claim_id,
        )
        or "unknown"
    )
    if run is not None:
        await conn.execute(
            """
            INSERT INTO adjudication_runs
                (run_id, claim_id, request_id, policy_id, model_name, prompt_version, verdict,
                 confidence, cited_clause_ids, retrieved_chunk_ids, evidence_sufficient,
                 latency_ms, input_tokens, output_tokens, estimated_cost_usd,
                 raw_response_redacted)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16)
            """,
            run.run_id,
            claim_id,
            request_id,
            run.policy_id,
            run.model_name,
            run.prompt_version,
            run.verdict,
            Decimal(f"{run.confidence:.3f}"),
            list(run.cited_clause_ids),
            list(run.retrieved_chunk_ids),
            run.evidence_sufficient,
            run.latency_ms,
            run.input_tokens,
            run.output_tokens,
            Decimal(f"{run.estimated_cost_usd:.6f}"),
            run.raw_response_redacted,
        )
        await conn.execute(
            "UPDATE claims SET latest_run_id = $2 WHERE claim_id = $1", claim_id, run.run_id
        )
    await _set_status(conn, claim_id, status)
    await _append_audit(
        conn,
        claim_id=claim_id,
        request_id=request_id,
        stage="adjudication",
        event_type=event_type,
        details={"status": status, **details},
    )


async def _set_status(conn: PoolConnectionProxy, claim_id: UUID, status: str) -> None:
    await conn.execute(
        "UPDATE claims SET status = $2, updated_at = NOW() WHERE claim_id = $1", claim_id, status
    )


async def find_unprocessed(pool: asyncpg.Pool, older_than_seconds: int) -> list[UUID]:
    """Claims whose intake, redaction or attachment processing is overdue."""
    rows = await pool.fetch(
        """
        SELECT claim_id FROM claims c
        WHERE status <> 'NEEDS_REDACTION_REVIEW' AND (
            ((status = 'PENDING' OR pii_vaulted_at IS NULL)
             AND created_at <= NOW() - make_interval(secs => $1))
            OR (status = 'SUBMITTED' AND submitted_at <= NOW() - make_interval(secs => $1))
            OR EXISTS (
                SELECT 1 FROM claim_attachments a
                WHERE a.claim_id = c.claim_id AND a.ocr_engine IS NULL
                  AND a.created_at <= NOW() - make_interval(secs => $1)))
        ORDER BY created_at LIMIT 100
        """,
        float(older_than_seconds),
    )
    return [row["claim_id"] for row in rows]


async def _intake_request_id(conn: PoolConnectionProxy, claim_id: UUID) -> str:
    """The intake request ID is carried forward so one ID traces a claim across stages."""
    request_id = await conn.fetchval(
        "SELECT request_id FROM audit_events WHERE claim_id = $1 ORDER BY event_id LIMIT 1",
        claim_id,
    )
    return str(request_id or "unknown")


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

"""MCP server (stdio) with read-only evidence tools for claims triage.

Usage: DATABASE_URL=... python -m claimguard.mcp_server.server

stdout carries the protocol, so all logging goes to stderr. Tools select only redacted columns and
their database session is read-only. Nothing here can change, approve or pay a claim.
"""

import logging
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

import asyncpg
from asyncpg.pool import PoolConnectionProxy
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from claimguard import db
from claimguard.triage.rules import invoice_ids

_MAX_MATCHES = 20
_READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)

Evidence = dict[str, Any]


async def policy_summary(conn: PoolConnectionProxy, policy_id: str) -> Evidence:
    row = await conn.fetchrow(
        """
        SELECT product_type, status, effective_from::text, effective_to::text,
               (SELECT count(*) FROM policy_chunks c WHERE c.policy_id = p.policy_id)::int
                   AS clause_count
        FROM policies p WHERE policy_id = $1
        """,
        policy_id,
    )
    return {"found": True, **dict(row)} if row else {"found": False}


async def claim_triage_context(conn: PoolConnectionProxy, claim_id: UUID) -> Evidence:
    row = await conn.fetchrow(
        """
        SELECT c.redacted_narrative, t.risk_band, t.risk_score, t.triggered_rules,
               (SELECT count(*) FROM claim_attachments a WHERE a.claim_id = c.claim_id)::int
                   AS attachment_count
        FROM claims c LEFT JOIN triage_assessments t ON t.assessment_id = c.latest_assessment_id
        WHERE c.claim_id = $1
        """,
        claim_id,
    )
    return {"found": True, **dict(row)} if row else {"found": False}


async def duplicate_artifacts(conn: PoolConnectionProxy, claim_id: UUID) -> Evidence:
    claim = await conn.fetchrow(
        "SELECT policy_id, incident_date FROM claims WHERE claim_id = $1", claim_id
    )
    if claim is None:
        return {"found": False}
    files = await conn.fetch(
        """
        SELECT DISTINCT other.claim_id::text, other.sha256
        FROM claim_attachments mine
        JOIN claim_attachments other
          ON other.sha256 = mine.sha256 AND other.claim_id <> mine.claim_id
        WHERE mine.claim_id = $1 ORDER BY 1, 2 LIMIT $2
        """,
        claim_id,
        _MAX_MATCHES,
    )
    texts = await conn.fetch(
        """
        SELECT extracted_text_redacted AS text FROM claim_attachments
        WHERE claim_id = $1 AND extracted_text_redacted IS NOT NULL
        """,
        claim_id,
    )
    invoices = []
    for invoice in sorted({i for row in texts for i in invoice_ids(row["text"])}):
        # SQL finds candidates that contain the number; Python confirms it is a whole match.
        candidates = await conn.fetch(
            """
            SELECT claim_id::text, extracted_text_redacted AS text FROM claim_attachments
            WHERE claim_id <> $1
              AND strpos(translate(
                    regexp_replace(upper(extracted_text_redacted), '[^A-Z0-9]', '', 'g'),
                    'OIL', '011'), $2) > 0
            ORDER BY created_at
            """,
            claim_id,
            invoice,
        )
        matches = [r["claim_id"] for r in candidates if invoice in invoice_ids(r["text"])]
        invoices += [{"claim_id": c, "invoice_id": invoice} for c in dict.fromkeys(matches)]
    same_event = await conn.fetch(
        """
        SELECT claim_id::text FROM claims
        WHERE policy_id = $1 AND incident_date = $2 AND claim_id <> $3
        ORDER BY created_at DESC LIMIT $4
        """,
        claim["policy_id"],
        claim["incident_date"],
        claim_id,
        _MAX_MATCHES,
    )
    return {
        "found": True,
        "file_matches": [dict(row) for row in files],
        "invoice_matches": invoices[:_MAX_MATCHES],
        # Context for the reviewer: family members can share a policy and an accident.
        "policy_date_matches": [row["claim_id"] for row in same_event],
    }


def build_server(database_url: str) -> MCPServer:
    pool: asyncpg.Pool | None = None

    @asynccontextmanager
    async def lifespan(_: MCPServer) -> AsyncIterator[None]:
        nonlocal pool
        pool = await db.create_pool(database_url, read_only=True)
        try:
            yield
        finally:
            await pool.close()

    async def read(query: Callable[[PoolConnectionProxy], Awaitable[Evidence]]) -> Evidence:
        assert pool is not None
        async with pool.acquire() as conn:
            return await query(conn)

    server = MCPServer(
        "claimguard-evidence",
        instructions="Read-only, redacted evidence about insurance claims and policies.",
        log_level="ERROR",
        lifespan=lifespan,
    )

    @server.tool(annotations=_READ_ONLY)
    async def get_policy_summary(policy_id: str) -> Evidence:
        """Product type, status, effective dates and number of clauses of a policy."""
        return await read(lambda conn: policy_summary(conn, policy_id))

    @server.tool(annotations=_READ_ONLY)
    async def get_claim_triage_context(claim_id: str) -> Evidence:
        """Redacted narrative, attachment count and latest fraud triage result of a claim."""
        parsed = _parse_id(claim_id)
        if parsed is None:
            return {"found": False}
        return await read(lambda conn: claim_triage_context(conn, parsed))

    @server.tool(annotations=_READ_ONLY)
    async def check_duplicate_artifacts(claim_id: str) -> Evidence:
        """Other claims with the same file, invoice number, or policy and incident date."""
        parsed = _parse_id(claim_id)
        if parsed is None:
            return {"found": False}
        return await read(lambda conn: duplicate_artifacts(conn, parsed))

    return server


def _parse_id(value: str) -> UUID | None:
    try:
        return UUID(value)
    except ValueError:
        return None


def main() -> None:
    logging.basicConfig(stream=sys.stderr, level=logging.ERROR)
    build_server(os.environ["DATABASE_URL"]).run("stdio")


if __name__ == "__main__":
    main()

"""Fraud triage step: gather evidence over MCP, apply the rules and store the result.

Runs before adjudication and its result is never sent to Gemini, so prompts, and the recorded demo
answers that depend on them, do not change.
"""

import asyncio
import os
import sys
import time
from collections.abc import Awaitable
from contextlib import suppress
from dataclasses import asdict
from datetime import date
from typing import Any
from uuid import UUID, uuid4

import asyncpg
from asyncpg.pool import PoolConnectionProxy
from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer

from claimguard import db
from claimguard.mcp_server import server as evidence
from claimguard.mcp_server.server import Evidence
from claimguard.triage.rules import (
    Assessment,
    Duplicates,
    Policy,
    RuleHit,
    TriageInput,
    assess,
    score,
)

_CALL_TIMEOUT_SECONDS = 5
_TOTAL_TIMEOUT_SECONDS = 20


def stdio_server(database_url: str) -> StdioServerParameters:
    """Run the evidence server as a child process that gets no secret but the database URL."""
    env = {"DATABASE_URL": database_url}
    if "PYTHONPATH" in os.environ:
        env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    return StdioServerParameters(
        command=sys.executable, args=["-m", "claimguard.mcp_server.server"], env=env
    )


class TriageService:
    def __init__(self, server: StdioServerParameters | MCPServer) -> None:
        self._server = server

    async def run(self, pool: asyncpg.Pool, claim_id: UUID) -> UUID | None:
        """Assess a submitted claim. Returns its assessment, or None if it is not ready.

        A retried job reuses the assessment already made for the same submission.
        """
        async with db.try_claim_lock(pool, claim_id) as conn:
            if conn is None:
                return None
            work = await db.load_for_triage(conn, claim_id)
            if work is None:
                return None
            if work.assessment_id is not None:
                return work.assessment_id

            found, calls = await self._gather(conn, claim_id, work.claim["policy_id"])
            try:
                result = _apply_rules(work, found)
            except Exception as exc:
                # Fail towards more scrutiny: never let a fault look like low risk.
                detail = {"error": type(exc).__name__}
                result = score((RuleHit("TRIAGE_ERROR", "HIGH", 60, detail),))
            assessment_id = uuid4()
            await db.save_triage(
                conn,
                claim_id,
                db.TriageRecord(
                    assessment_id=assessment_id,
                    risk_band=result.band,
                    risk_score=result.score,
                    priority=result.priority,
                    recommended_action=result.recommended_action,
                    triggered_rules=[asdict(hit) for hit in result.hits],
                    mcp_tool_calls=calls,
                ),
            )
            return assessment_id

    async def _gather(
        self, conn: PoolConnectionProxy, claim_id: UUID, policy_id: str
    ) -> tuple[dict[str, Evidence], list[dict[str, Any]]]:
        """Make exactly three tool calls. Any that fail are answered straight from the database."""
        requests = {
            "get_policy_summary": {"policy_id": policy_id},
            "get_claim_triage_context": {"claim_id": str(claim_id)},
            "check_duplicate_artifacts": {"claim_id": str(claim_id)},
        }
        found: dict[str, Evidence] = {}
        calls: list[dict[str, Any]] = []
        with suppress(Exception):  # A failure leaves its tools unanswered; see below.
            async with (
                asyncio.timeout(_TOTAL_TIMEOUT_SECONDS),
                Client(self._server, read_timeout_seconds=_CALL_TIMEOUT_SECONDS) as client,
            ):
                for name, arguments in requests.items():
                    started = time.perf_counter()
                    reply = await client.call_tool(name, arguments)
                    if reply.is_error or not isinstance(reply.structured_content, dict):
                        continue
                    found[name] = reply.structured_content
                    calls.append(_call(name, started, found[name], "mcp"))

        fallbacks: dict[str, Awaitable[Evidence]] = {}
        for name in requests:
            if name in found:
                continue
            if name == "get_policy_summary":
                fallbacks[name] = evidence.policy_summary(conn, policy_id)
            elif name == "get_claim_triage_context":
                fallbacks[name] = evidence.claim_triage_context(conn, claim_id)
            else:
                fallbacks[name] = evidence.duplicate_artifacts(conn, claim_id)
        for name, query in fallbacks.items():
            started = time.perf_counter()
            found[name] = await query
            calls.append(_call(name, started, found[name], "direct_fallback"))
        return found, calls


def _apply_rules(work: db.TriageWork, found: dict[str, Evidence]) -> Assessment:
    policy = found["get_policy_summary"]
    duplicates = found["check_duplicate_artifacts"]
    return assess(
        TriageInput(
            incident_date=work.claim["incident_date"],
            claimed_amount=work.claim["claimed_amount"],
            policy=Policy(
                status=policy["status"],
                effective_from=date.fromisoformat(policy["effective_from"]),
                effective_to=(
                    date.fromisoformat(policy["effective_to"]) if policy["effective_to"] else None
                ),
            )
            if policy["found"]
            else None,
            bill_texts=work.bill_texts,
            duplicates=Duplicates(
                file_claims=_claims(duplicates["file_matches"]),
                invoice_claims=_claims(duplicates["invoice_matches"]),
            ),
        )
    )


def _claims(matches: list[dict[str, str]]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(match["claim_id"] for match in matches))


def _call(name: str, started: float, result: Evidence, source: str) -> dict[str, Any]:
    return {
        "tool_name": name,
        "duration_ms": round((time.perf_counter() - started) * 1000),
        "result_summary": _summarise(name, result),
        "source": source,
    }


def _summarise(name: str, result: Evidence) -> str:
    """Counts and codes only: this goes into the audit trail."""
    if not result["found"]:
        return "not found"
    if name == "get_policy_summary":
        return f"{result['product_type']} {result['status']}, {result['clause_count']} clauses"
    if name == "get_claim_triage_context":
        previous = result["risk_band"] or "none"
        return f"{result['attachment_count']} attachments, previous band {previous}"
    return (
        f"{len(result['file_matches'])} file, {len(result['invoice_matches'])} invoice, "
        f"{len(result['policy_date_matches'])} policy/date matches"
    )

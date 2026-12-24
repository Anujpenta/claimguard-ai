"""Queue consumer: accepts claims, redacts and vaults their content, then adjudicates them."""

import asyncio
import contextlib
import json
import logging
import signal
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import UUID

import asyncpg

from claimguard import db
from claimguard.config import Settings
from claimguard.ingestion import pdf_ocr, redactor
from claimguard.rag.adjudicator import AdjudicationService
from claimguard.redis_client import RedisClient
from claimguard.storage import AttachmentStorage
from claimguard.triage.engine import TriageService, stdio_server
from claimguard.vault import Vault

logger = logging.getLogger("claimguard.worker")

HEARTBEAT = Path(tempfile.gettempdir()) / "claimguard-worker.heartbeat"
POLL_SECONDS = 5


def _log(level: int, event: str, **fields: object) -> None:
    logger.log(level, json.dumps({"event": event, **fields}, default=str))


class RedactionPipeline:
    """Stage 2: OCR new attachments, redact all of a claim's text and vault the raw values."""

    def __init__(self, vault: Vault, storage: AttachmentStorage) -> None:
        self._vault = vault
        self._storage = storage

    async def run(self, pool: asyncpg.Pool, claim_id: UUID) -> bool:
        """Process whatever is outstanding. Returns False if there was nothing to do."""
        async with db.try_claim_lock(pool, claim_id) as conn:
            if conn is None:
                # Another worker has this claim. If it misses a new file, the sweep retries.
                return False
            work = await db.load_for_redaction(conn, claim_id)
            if work is None:
                return False
            try:
                plan = await self._prepare(claim_id, *work)
            except Exception as exc:
                # Never guess about PII: stop here until someone resubmits the claim.
                reason = type(exc).__name__
                await db.save_redaction_failure(conn, claim_id, reason)
                _log(logging.ERROR, "redaction_failed", claim_id=claim_id, error=reason)
                return True
            await db.save_redaction(conn, claim_id, plan)
        _log(logging.INFO, "claim_redacted", claim_id=claim_id, **plan.summary)
        return True

    async def _prepare(
        self,
        claim_id: UUID,
        claim: asyncpg.Record,
        attachments: list[asyncpg.Record],
        vaulted: list[asyncpg.Record],
    ) -> db.RedactionPlan:
        # Everything is redacted together each time, so a name first seen in a later
        # bill is also removed from the narrative and from earlier bills.
        raw = {
            row["scope"]: self._vault.decrypt(
                row["encrypted_value"],
                claim_id=claim_id,
                scope=row["scope"],
                token=row["token"],
            )
            for row in vaulted
        }
        new_scopes: list[str] = []
        if claim["pii_vaulted_at"] is None:
            raw["narrative"] = claim["narrative"]
            new_scopes.append("narrative")
            if claim["claimant_name"]:
                raw["claimant_name"] = claim["claimant_name"]
                new_scopes.append("claimant_name")

        engines: dict[UUID, str] = {}
        failures: Counter[str] = Counter()
        for attachment in attachments:
            attachment_id = attachment["attachment_id"]
            engines[attachment_id] = attachment["ocr_engine"]
            if attachment["ocr_engine"] is None:
                HEARTBEAT.touch()
                try:
                    extraction = await asyncio.to_thread(
                        pdf_ocr.extract_text,
                        self._storage.path(attachment["storage_uri"]),
                        attachment["content_type"],
                    )
                except Exception as exc:
                    # Usually a damaged file, so mark it failed instead of retrying forever.
                    engines[attachment_id] = "failed"
                    failures[type(exc).__name__] += 1
                else:
                    engines[attachment_id] = extraction.engine
                    raw[f"attachment:{attachment_id}"] = extraction.text
                    new_scopes.append(f"attachment:{attachment_id}")

        # Text that a reviewer corrected is kept, not redacted afresh from the raw original.
        corrected = {
            f"attachment:{row['attachment_id']}": str(row["extracted_text_redacted"])
            for row in attachments
            if (row["ocr_engine"] or "").endswith("human")
        }
        if claim["redaction_summary"].get("narrative_corrected"):
            corrected["narrative"] = str(claim["redacted_narrative"])

        claimant_name = raw.get("claimant_name")

        def tokenise(kind: str, value: str) -> str:
            return self._vault.token(claim_id, kind, value)

        sources = {scope: text for scope, text in raw.items() if scope != "claimant_name"}
        try:
            redactions = await asyncio.to_thread(
                redactor.redact, sources, tokenise, claimant_name
            )
        except Exception:
            if not set(sources) <= set(corrected):
                raise
            redactions = {}  # Redaction still fails, but a human has supplied every text.
        known = [(e.type, e.value) for r in redactions.values() for e in r.entities]
        if claimant_name:
            known.append(("CLAIMANT", claimant_name))
        final = {scope: redaction.text for scope, redaction in redactions.items()} | {
            scope: redactor.scrub(text, known, tokenise, claimant_name)
            for scope, text in corrected.items()
        }

        entries = [
            self._entry(
                claim_id,
                scope,
                "RAW_TEXT",
                raw[scope],
                self._vault.token(claim_id, "RAW_TEXT", raw[scope]),
            )
            for scope in new_scopes
        ]
        if claimant_name:
            token = self._vault.token(claim_id, "CLAIMANT", claimant_name)
            entries.append(
                self._entry(claim_id, "claimant_name", "CLAIMANT", claimant_name, token)
            )
        entries += [
            self._entry(claim_id, scope, entity.type, entity.value, entity.token)
            for scope, redaction in redactions.items()
            for entity in redaction.entities
        ]
        totals: Counter[str] = Counter()
        for redaction in redactions.values():
            totals.update(redaction.counts)
        texts = {
            attachment_id: final.get(f"attachment:{attachment_id}") for attachment_id in engines
        }
        summary: dict[str, Any] = {
            "total": sum(totals.values()),
            "by_type": dict(sorted(totals.items())),
            "attachments_processed": sum(text is not None for text in texts.values()),
            "attachments_failed": sum(engine == "failed" for engine in engines.values()),
        }
        if "narrative" in corrected:
            summary["narrative_corrected"] = True
        return db.RedactionPlan(
            vault_entries=entries,
            redacted_narrative=final["narrative"],
            attachments={
                attachment_id: (text, engines[attachment_id])
                for attachment_id, text in texts.items()
            },
            summary=summary,
            audit_details={**summary, "failure_types": dict(failures)},
        )

    def _entry(
        self, claim_id: UUID, scope: str, entity_type: str, value: str, token: str
    ) -> db.VaultEntry:
        return db.VaultEntry(
            scope=scope,
            token=token,
            entity_type=entity_type,
            value_hash=self._vault.value_hash(claim_id, entity_type, value),
            encrypted_value=self._vault.encrypt(
                value, claim_id=claim_id, scope=scope, token=token
            ),
        )


def build_vault(settings: Settings) -> Vault:
    if settings.pii_vault_pepper is None:
        raise RuntimeError("PII_VAULT_PEPPER is required by the worker")
    return Vault(settings.pii_vault_pepper.get_secret_value())


async def process_one(
    pool: asyncpg.Pool,
    redis: RedisClient,
    pipeline: RedactionPipeline | None = None,
    adjudication: AdjudicationService | None = None,
    triage: TriageService | None = None,
    *,
    timeout_seconds: int = POLL_SECONDS,
) -> bool:
    """Handle at most one job. Returns False if the queue stayed empty.

    The running worker always passes every stage. Without triage, a claim stops at its
    adjudication outcome instead of moving on to PENDING_HUMAN_APPROVAL.
    """
    raw = await redis.dequeue_claim(timeout_seconds)
    if raw is None:
        return False
    try:
        claim_id = UUID(raw)
    except ValueError:
        _log(logging.ERROR, "invalid_job_dropped")
        return True
    changed = await db.mark_queued_for_processing(pool, claim_id)
    redacted = await pipeline.run(pool, claim_id) if pipeline else False
    if changed or not redacted:
        _log(logging.INFO, "claim_queued" if changed else "nothing_to_redact", claim_id=claim_id)
    if adjudication:
        HEARTBEAT.touch()
        assessment_id = await triage.run(pool, claim_id) if triage else None
        if triage and assessment_id is None:
            return True  # Not submitted, not ready, or handled by another worker.
        status = await adjudication.run(pool, claim_id, assessment_id)
        if status:
            _log(logging.INFO, "claim_adjudicated", claim_id=claim_id, status=status)
    return True


async def requeue_stale(pool: asyncpg.Pool, redis: RedisClient, older_than_seconds: int) -> int:
    """Re-enqueue unfinished claims whose job was lost, e.g. in a crash after the DB commit."""
    stale = await db.find_unprocessed(pool, older_than_seconds)
    for claim_id in stale:
        await redis.enqueue_claim(claim_id)
    if stale:
        _log(logging.WARNING, "stale_claims_requeued", count=len(stale))
    return len(stale)


async def _seed_demo() -> None:
    """Load the demo in a child process, so that this worker is free to process the claims."""
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "scripts/seed_demo.py",
        "--if-empty",
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    code = await process.wait()
    _log(logging.INFO if code == 0 else logging.ERROR, "demo_seed_finished", exit_code=code)


async def run(settings: Settings) -> None:
    vault = build_vault(settings)
    pipeline = RedactionPipeline(vault, AttachmentStorage(settings.storage_root))
    adjudication = AdjudicationService.from_settings(settings, vault)
    triage = TriageService(stdio_server(settings.database_url))
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):  # Windows
            loop.add_signal_handler(sig, stop.set)

    pool = await db.create_pool(settings.database_url)
    redis = RedisClient(settings)
    _log(
        logging.INFO,
        "worker_started",
        provider=settings.gemini_provider,
        adjudication_ready=adjudication.ready,
    )
    # Kept in a variable because the event loop holds only weak references to tasks.
    seeding = asyncio.create_task(_seed_demo()) if settings.auto_seed_demo else None
    try:
        while not stop.is_set():
            try:
                # Sweep only when idle, so a backlog is never enqueued twice.
                if not await process_one(pool, redis, pipeline, adjudication, triage):
                    await requeue_stale(pool, redis, settings.stale_pending_seconds)
                HEARTBEAT.touch()
            except Exception as exc:
                # The transaction rolled back, so the sweep will find the claim and retry it.
                _log(logging.ERROR, "worker_error", error=type(exc).__name__)
                await asyncio.sleep(2)
    finally:
        if seeding:
            seeding.cancel()
        await redis.close()
        await pool.close()
        _log(logging.INFO, "worker_stopped")


def main() -> None:
    settings = Settings()  # type: ignore[call-arg]
    logging.basicConfig(stream=sys.stdout, level=settings.log_level.upper(), format="%(message)s")
    # httpx logs every request URL at INFO.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(run(settings))


if __name__ == "__main__":
    main()

"""Queue consumer: accepts PENDING claims, then extracts, redacts and vaults their content."""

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
from claimguard.redis_client import RedisClient
from claimguard.storage import AttachmentStorage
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
            claim, attachments, vaulted = work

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

            redactions = await asyncio.to_thread(
                redactor.redact, raw, lambda kind, value: self._vault.token(claim_id, kind, value)
            )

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
            entries += [
                self._entry(claim_id, scope, entity.type, entity.value, entity.token)
                for scope, redaction in redactions.items()
                for entity in redaction.entities
            ]
            totals: Counter[str] = Counter()
            for redaction in redactions.values():
                totals.update(redaction.counts)
            texts = {
                attachment_id: redactions.get(f"attachment:{attachment_id}")
                for attachment_id in engines
            }
            summary: dict[str, Any] = {
                "total": sum(totals.values()),
                "by_type": dict(sorted(totals.items())),
                "attachments_processed": sum(text is not None for text in texts.values()),
                "attachments_failed": sum(engine == "failed" for engine in engines.values()),
            }
            await db.save_redaction(
                conn,
                claim_id,
                vault_entries=entries,
                redacted_narrative=redactions["narrative"].text,
                attachments={
                    attachment_id: (text.text if text else None, engines[attachment_id])
                    for attachment_id, text in texts.items()
                },
                summary=summary,
                audit_details={**summary, "failure_types": dict(failures)},
            )
        _log(logging.INFO, "claim_redacted", claim_id=claim_id, **summary)
        return True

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


def build_pipeline(settings: Settings) -> RedactionPipeline:
    if settings.pii_vault_pepper is None:
        raise RuntimeError("PII_VAULT_PEPPER is required by the worker")
    return RedactionPipeline(
        Vault(settings.pii_vault_pepper.get_secret_value()),
        AttachmentStorage(settings.storage_root),
    )


async def process_one(
    pool: asyncpg.Pool,
    redis: RedisClient,
    pipeline: RedactionPipeline | None = None,
    *,
    timeout_seconds: int = POLL_SECONDS,
) -> bool:
    """Handle at most one job. Returns False if the queue stayed empty.

    The running worker always passes a pipeline; without one, only the status changes.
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
        _log(logging.INFO, "claim_queued" if changed else "job_skipped", claim_id=claim_id)
    return True


async def requeue_stale(pool: asyncpg.Pool, redis: RedisClient, older_than_seconds: int) -> int:
    """Re-enqueue unfinished claims whose job was lost, e.g. in a crash after the DB commit."""
    stale = await db.find_unprocessed(pool, older_than_seconds)
    for claim_id in stale:
        await redis.enqueue_claim(claim_id)
    if stale:
        _log(logging.WARNING, "stale_claims_requeued", count=len(stale))
    return len(stale)


async def run(settings: Settings) -> None:
    pipeline = build_pipeline(settings)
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
                if not await process_one(pool, redis, pipeline):
                    await requeue_stale(pool, redis, settings.stale_pending_seconds)
                HEARTBEAT.touch()
            except Exception as exc:
                # The transaction rolled back, so the sweep will find the claim and retry it.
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

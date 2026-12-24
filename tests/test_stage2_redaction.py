"""Stage 2 acceptance tests: extraction, redaction, the PII vault and uploads."""

import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID, uuid4

import asyncpg
import pytest
from conftest import ROOT, Stack, StackFactory
from cryptography.exceptions import InvalidTag

from claimguard.config import Settings
from claimguard.ingestion import pdf_ocr, redactor
from claimguard.storage import AttachmentStorage
from claimguard.vault import Vault
from claimguard.workers.intake_worker import RedactionPipeline, process_one, requeue_stale

pytestmark = pytest.mark.anyio
needs_tesseract = pytest.mark.skipif(
    shutil.which("tesseract") is None, reason="needs Tesseract: docker compose run --rm tests"
)

BILLS_DIR = ROOT / "fixtures" / "bills"
BILLS: list[dict[str, Any]] = json.loads((BILLS_DIR / "manifest.json").read_text("utf-8"))["bills"]
CLEAN = next(b for b in BILLS if b["file"] == "bill_health_clean_01.pdf")
NOISY = next(b for b in BILLS if b["file"] == "bill_health_noisy_02.png")
PEPPER = "test-pepper-0123456789-0123456789-abcdef"
NARRATIVE = (
    "My name is Jordan Whitfield and I fell at work on 2026-01-15. Dr. Elena Marsh treated my "
    "fracture. Call me on (202) 555-0143. Whitfield, claim total 1250.50."
)
NARRATIVE_PII = ["Jordan", "Whitfield", "Elena", "Marsh", "555-0143"]


def pii_values(bill: dict[str, Any]) -> list[str]:
    return [value for values in bill["pii"].values() for value in values]


def flat(text: str) -> str:
    return " ".join(text.split())


def fake_token(kind: str, value: str) -> str:
    return f"{kind}#{hashlib.sha256(value.casefold().encode()).hexdigest()[:12].upper()}"


def redact_one(text: str) -> str:
    return redactor.redact({"text": text}, fake_token)["text"].text


class Env:
    """An in-process API plus a worker pipeline sharing one storage directory."""

    def __init__(self, stack: Stack, storage_root: Path) -> None:
        self.stack = stack
        self.storage_root = storage_root
        self.vault = Vault(PEPPER)
        self.pipeline = RedactionPipeline(self.vault, AttachmentStorage(storage_root))

    async def create(self, narrative: str = NARRATIVE) -> str:
        response = await self.stack.client.post(
            "/claims",
            json={
                "policy_id": "POL-1001",
                "claim_type": "HEALTH",
                "incident_date": "2026-01-15",
                "claimed_amount": 1250.50,
                "narrative": narrative,
            },
            headers={"Idempotency-Key": str(uuid4()), "X-Request-ID": "req-stage2"},
        )
        assert response.status_code == 202
        return str(response.json()["claim_id"])

    async def upload(self, claim_id: str, data: bytes, name: str = "bill.pdf") -> Any:
        return await self.stack.client.post(
            f"/claims/{claim_id}/attachments", files={"file": (name, data)}
        )

    async def work(self) -> None:
        while await self.stack.redis.queue_length():
            await process_one(
                self.stack.pool, self.stack.redis, self.pipeline, timeout_seconds=1
            )

    async def get(self, claim_id: str) -> Any:
        return await self.stack.client.get(f"/claims/{claim_id}")


@pytest.fixture
async def env(make_stack: StackFactory, tmp_path: Path) -> Any:
    async with make_stack(
        rate_limit_capacity=100, storage_root=tmp_path, max_upload_bytes=200_000
    ) as stack:
        yield Env(stack, tmp_path)


# --- Extraction and redaction ---


@needs_tesseract
@pytest.mark.parametrize("bill", BILLS, ids=lambda b: b["file"])
async def test_fixture_bill_is_read_and_redacted(bill: dict[str, Any]) -> None:
    path = BILLS_DIR / bill["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == bill["sha256"]
    content_type = "application/pdf" if path.suffix == ".pdf" else "image/png"

    extraction = pdf_ocr.extract_text(path, content_type)
    assert extraction.engine == ("tesseract" if bill["scanned"] else "pypdf")
    raw = flat(extraction.text)
    # Guards against passing just because OCR failed to read the PII at all.
    assert [v for v in [*pii_values(bill), *bill["facts"]] if v not in raw] == []

    result = redactor.redact({"bill": extraction.text}, fake_token)["bill"]
    redacted = flat(result.text)
    assert [v for v in pii_values(bill) if v in redacted] == []
    assert [v for v in bill["facts"] if v not in redacted] == []
    assert set(bill["pii"]) <= set(result.counts)


@pytest.mark.parametrize("degrees", [-6.0, -2.4, 0.0, 1.9, 6.0])
async def test_skew_estimate_levels_text(degrees: float) -> None:
    page = pdf_ocr._render_page(BILLS_DIR / "bill_health_clean_01.pdf", 0)
    skewed = pdf_ocr._rotate(page, degrees, background=255)
    assert pdf_ocr.estimate_skew(skewed) == pytest.approx(-degrees, abs=0.3)


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("my name is john smith and i slipped", "john smith"),
        ("Patient: priya raman\nWard 3", "priya raman"),
        ("Patient: José Ángel Núñez, admitted", "José Ángel Núñez"),
        ("SSN 900-11-2222", "900-11-2222"),
        ("Aadhaar 1234 5678 9012", "1234 5678 9012"),
        ("PAN ABCDE1234F", "ABCDE1234F"),
        ("call +91 98765 43210 today", "98765 43210"),
        ("call 2025550111 today", "2025550111"),
        ("paid with 4111 1111 1111 1111.", "4111 1111 1111 1111"),
        ("IBAN GB82 WEST 1234 5698 7654 32", "GB82 WEST 1234 5698 7654 32"),
        ("Account number is 000123456789", "000123456789"),
        ("I was born on 12 March 1984.", "12 March 1984"),
        ("I live at 42 Elm Street, Springfield", "42 Elm Street"),
        ("VIN: 1HGCM82633A004352", "1HGCM82633A004352"),
        ("write to j.smith+claims@example.org", "j.smith+claims@example.org"),
    ],
)
async def test_identifiers_in_free_text_are_redacted(text: str, secret: str) -> None:
    redacted = redact_one(text)
    assert secret not in redacted
    assert "#" in redacted


async def test_claim_facts_survive_redaction() -> None:
    text = (
        "Patient: admitted with a closed fracture. Claimed 1250.50 on 2026-01-15 under policy "
        "POL-1001, invoice INV-H-2026-0101. I will grant access to the records."
    )
    assert redact_one(text) == text


async def test_name_found_in_one_text_is_removed_from_all() -> None:
    texts = {
        "bill": "Patient: Jordan Whitfield",
        "narrative": "WHITFIELD slipped. jordan whitfield signed. I grant access.",
    }
    results = redactor.redact(texts, fake_token)
    token = fake_token("CLAIMANT", "Jordan Whitfield")
    assert results["bill"].text == f"Patient: {token}"
    assert results["narrative"].text == f"{token} slipped. {token} signed. I grant access."


# --- Vault ---


async def test_vault_encryption_is_versioned_randomised_and_bound_to_its_row() -> None:
    vault, claim_id = Vault(PEPPER), uuid4()
    context: dict[str, Any] = {"claim_id": claim_id, "scope": "narrative", "token": "PHONE#1"}
    first, second = (vault.encrypt("555-0143", **context) for _ in range(2))

    assert first.startswith("v1:") and first != second
    assert vault.decrypt(first, **context) == "555-0143"
    with pytest.raises(InvalidTag):
        vault.decrypt(first, **{**context, "claim_id": uuid4()})
    with pytest.raises(InvalidTag):
        Vault(PEPPER + "x").decrypt(first, **context)
    with pytest.raises(ValueError, match="version"):
        vault.decrypt("v9:" + first[3:], **context)
    with pytest.raises(ValueError, match="32 characters"):
        Vault("short")


async def test_tokens_are_stable_within_a_claim_and_differ_between_claims() -> None:
    vault, claim_a, claim_b = Vault(PEPPER), uuid4(), uuid4()
    token = vault.token(claim_a, "PHONE", "(202) 555-0143")
    assert token == vault.token(claim_a, "PHONE", "202-555-0143")
    assert token != vault.token(claim_b, "PHONE", "(202) 555-0143")
    assert vault.value_hash(claim_a, "PHONE", "1") != vault.value_hash(claim_b, "PHONE", "1")


# --- End to end ---


@needs_tesseract
async def test_claim_and_bills_are_redacted_and_vaulted(
    env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    claim_id = await env.create()
    for bill in (CLEAN, NOISY):
        response = await env.upload(claim_id, (BILLS_DIR / bill["file"]).read_bytes())
        assert response.status_code == 202
        assert response.json()["ocr_engine"] is None
    await env.work()

    secrets = [*NARRATIVE_PII, *pii_values(CLEAN), *pii_values(NOISY)]
    response = await env.get(claim_id)
    body = response.json()
    assert [s for s in secrets if s in response.text] == []
    assert "1250.50" in body["redacted_narrative"] and "2026-01-15" in body["redacted_narrative"]
    assert [a["ocr_engine"] for a in body["attachments"]] == ["pypdf", "tesseract"]
    assert body["redaction_summary"]["attachments_processed"] == 2
    assert body["redaction_summary"]["by_type"]["CLAIMANT"] >= 3

    # Apart from the vault, no stored column holds raw values any more.
    pool = env.stack.pool
    claim = await pool.fetchrow("SELECT * FROM claims WHERE claim_id = $1", claim_id)
    assert claim["narrative"] == "[REDACTED_MOVED_TO_VAULT]"
    assert claim["pii_vaulted_at"] is not None
    attachments = await pool.fetch("SELECT * FROM claim_attachments WHERE claim_id = $1", claim_id)
    audit = await pool.fetch("SELECT * FROM audit_events WHERE claim_id = $1", claim_id)
    vault_rows = await pool.fetch("SELECT * FROM pii_vault WHERE claim_id = $1", claim_id)
    stored = repr([dict(row) for row in [claim, *attachments, *audit, *vault_rows]])
    assert [s for s in secrets if s in stored] == []
    assert [s for s in secrets if s in caplog.text] == []

    # The vault can still reproduce the originals.
    opened = {
        (row["scope"], row["entity_type"], env.vault.decrypt(
            row["encrypted_value"], claim_id=UUID(claim_id), scope=row["scope"], token=row["token"]
        ))
        for row in vault_rows
    }  # fmt: skip
    assert ("narrative", "RAW_TEXT", NARRATIVE) in opened
    assert ("narrative", "CLAIMANT", "Jordan Whitfield") in opened
    assert sum(kind == "RAW_TEXT" for _, kind, _ in opened) == 3

    redaction_events = [e for e in audit if e["stage"] == "redaction"]
    assert [e["event_type"] for e in redaction_events] == ["PII_REDACTED"]
    assert redaction_events[0]["request_id"] == "req-stage2"
    assert redaction_events[0]["details"]["total"] == body["redaction_summary"]["total"]


async def test_same_person_gets_unrelated_tokens_in_different_claims(env: Env) -> None:
    claim_ids = [await env.create(), await env.create()]
    await env.work()
    tokens = [
        {
            row["token"]
            for row in await env.stack.pool.fetch(
                "SELECT token FROM pii_vault WHERE claim_id = $1", claim_id
            )
        }
        for claim_id in claim_ids
    ]
    assert len(tokens[0]) == len(tokens[1]) >= 4
    assert tokens[0].isdisjoint(tokens[1])


async def test_later_bill_updates_earlier_text_with_matching_tokens(env: Env) -> None:
    claim_id = await env.create("Whitfield slipped on a wet floor.")
    await env.work()
    await env.upload(claim_id, (BILLS_DIR / CLEAN["file"]).read_bytes())
    await env.work()

    token = env.vault.token(UUID(claim_id), "CLAIMANT", "Jordan Whitfield")
    body = (await env.get(claim_id)).json()
    assert body["redacted_narrative"] == f"{token} slipped on a wet floor."
    bill_text = await env.stack.pool.fetchval(
        "SELECT extracted_text_redacted FROM claim_attachments WHERE claim_id = $1", claim_id
    )
    assert f"Patient: {token}" in bill_text


async def test_redelivered_job_does_nothing(env: Env) -> None:
    claim_id = await env.create()
    await env.stack.redis.enqueue_claim(UUID(claim_id))
    await env.work()
    events = (await env.get(claim_id)).json()["audit_events"]
    assert [e["event_type"] for e in events] == [
        "CLAIM_RECEIVED",
        "STATUS_CHANGED",
        "PII_REDACTED",
    ]


async def test_damaged_file_is_marked_failed_and_not_retried(env: Env) -> None:
    claim_id = await env.create()
    await env.upload(claim_id, b"%PDF-1.7 this is not a real document")
    await env.work()
    body = (await env.get(claim_id)).json()
    assert body["attachments"][0]["ocr_engine"] == "failed"
    assert body["redaction_summary"]["attachments_failed"] == 1
    assert "Whitfield" not in body["redacted_narrative"]
    assert await env.pipeline.run(env.stack.pool, UUID(claim_id)) is False


async def test_lost_attachment_job_is_recovered(env: Env) -> None:
    claim_id = await env.create()
    await env.work()
    await env.upload(claim_id, (BILLS_DIR / CLEAN["file"]).read_bytes())
    await env.stack.redis.redis.delete(env.stack.redis.queue_key)
    await requeue_stale(env.stack.pool, env.stack.redis, 0)
    queued = await env.stack.redis.redis.lrange(env.stack.redis.queue_key, 0, -1)
    assert claim_id in queued


# --- Upload endpoint ---


async def test_upload_is_stored_by_hash_and_repeat_is_idempotent(env: Env) -> None:
    claim_id = await env.create()
    data = (BILLS_DIR / CLEAN["file"]).read_bytes()
    first = await env.upload(claim_id, data, "jordan-whitfield.pdf")
    second = await env.upload(claim_id, data, "renamed.pdf")

    assert first.status_code == second.status_code == 202
    assert first.json() == second.json()
    assert second.headers["X-Idempotent-Replay"] == "true"
    assert "whitfield" not in first.text.lower()
    digest = hashlib.sha256(data).hexdigest()
    files = [p for p in env.storage_root.rglob("*") if p.is_file()]
    assert files == [env.storage_root / claim_id / f"{digest}.pdf"]
    assert files[0].read_bytes() == data
    assert await env.stack.redis.queue_length() == 2  # The claim itself plus one upload.


async def test_invalid_uploads_are_rejected(env: Env) -> None:
    claim_id = await env.create()
    pdf = b"%PDF-1.7\n"
    # Just over the limit, then far enough over to be refused from its Content-Length alone.
    assert (await env.upload(claim_id, pdf + b"0" * 200_000)).status_code == 413
    assert (await env.upload(claim_id, pdf + b"0" * 900_000)).status_code == 413
    assert (await env.upload(claim_id, b"MZ executable", "bill.pdf")).status_code == 415
    assert (await env.upload(claim_id, b"")).status_code == 415
    assert (await env.upload(str(uuid4()), pdf)).status_code == 404

    url = f"/claims/{claim_id}/attachments"
    assert (await env.stack.client.post(url, files={"other": pdf})).status_code == 400
    assert (await env.stack.client.post(url, json={"file": "x"})).status_code == 400

    async def chunks() -> Any:
        yield pdf

    assert (await env.stack.client.post(url, content=chunks())).status_code == 411
    assert not list(env.storage_root.rglob("*.*"))


# --- Migration ---


async def test_migration_matches_fresh_schema_and_is_repeatable(base_settings: Settings) -> None:
    name = "claimguard_test_migration"
    url = urlunsplit(urlsplit(base_settings.database_url)._replace(path=f"/{name}"))
    admin = await asyncpg.connect(base_settings.database_url)
    try:
        await admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        await admin.execute(f"CREATE DATABASE {name}")
        conn = await asyncpg.connect(url)
        try:
            await conn.execute((ROOT / "infra/init.sql").read_text("utf-8"))
            fresh = await _describe_schema(conn)
            # Back to the Stage 1 schema, holding a claim that must survive the upgrade.
            await conn.execute(
                """
                DROP TABLE pii_vault, claim_attachments;
                ALTER TABLE claims DROP COLUMN redacted_narrative, DROP COLUMN redaction_summary,
                                   DROP COLUMN pii_vaulted_at;
                INSERT INTO claims (claim_id, idempotency_key, request_hash, policy_id, claim_type,
                                    incident_date, claimed_amount, narrative)
                VALUES (gen_random_uuid(), 'k', 'h', 'p', 'AUTO', '2026-01-01', 1, 'kept');
                """
            )
            assert await _describe_schema(conn) != fresh
            migration = (ROOT / "infra/migrations/002_stage2_vault.sql").read_text("utf-8")
            await conn.execute(migration)
            await conn.execute(migration)
            assert await _describe_schema(conn) == fresh
            assert await conn.fetchval("SELECT narrative FROM claims") == "kept"
        finally:
            await conn.close()
        await admin.execute(f"DROP DATABASE {name} WITH (FORCE)")
    finally:
        await admin.close()


async def _describe_schema(conn: asyncpg.Connection) -> list[tuple[Any, ...]]:
    columns = await conn.fetch(
        """
        SELECT table_name, column_name, data_type, is_nullable, column_default
        FROM information_schema.columns WHERE table_schema = 'public' ORDER BY 1, 2
        """
    )
    indexes = await conn.fetch(
        "SELECT tablename, indexdef FROM pg_indexes WHERE schemaname = 'public' ORDER BY 1, 2"
    )
    constraints = await conn.fetch(
        """
        SELECT conrelid::regclass::text, pg_get_constraintdef(oid) FROM pg_constraint
        WHERE connamespace = 'public'::regnamespace ORDER BY 1, 2
        """
    )
    return [tuple(row) for row in [*columns, *indexes, *constraints]]

"""Stage 5 acceptance tests: workbench, review packet, audit replay, demo tools and eval gate."""

import copy
import json
import re
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import asyncpg
import pytest
from conftest import ROOT, StackFactory
from pydantic import SecretStr
from test_stage2_redaction import _describe_schema, needs_tesseract
from test_stage3_rag import SpyModel, answer
from test_stage4_triage_mcp import (
    FRACTURE,
    KEY_SETTING,
    ReviewEnv,
    auth,
    bill,
    drop_database,
    fresh_database,
    open_env,
)

from claimguard.audit.trace import provider_mode
from claimguard.auth import Role
from claimguard.config import Settings
from claimguard.rag.embeddings import RetryableProviderError
from claimguard.redis_client import RedisClient

sys.path.insert(0, str(ROOT / "scripts"))
import reset_demo  # noqa: E402
import run_eval  # noqa: E402
import seed_demo  # noqa: E402

pytestmark = pytest.mark.anyio

STATIC = ROOT / "src/claimguard/ui/static"


@pytest.fixture
async def review(
    make_stack: StackFactory, base_settings: Settings, tmp_path: Path
) -> AsyncIterator[ReviewEnv]:
    async for env in open_env(make_stack, base_settings, tmp_path):
        yield env


async def fetch(env: ReviewEnv, path: str, role: Role | None = Role.ADJUSTER) -> Any:
    return await env.stack.client.get(path, headers=auth(role) if role else {})


# --- Workbench ---


async def test_workbench_is_served_with_a_strict_policy(review: ReviewEnv) -> None:
    for path, kind in (
        ("/", "text/html"),
        ("/static/app.js", "javascript"),
        ("/static/styles.css", "text/css"),
        ("/static/icon.svg", "image/svg+xml"),
    ):
        response = await fetch(review, path, None)
        assert response.status_code == 200 and kind in response.headers["Content-Type"]
        policy = response.headers["Content-Security-Policy"]
        assert "default-src 'none'" in policy and "unsafe" not in policy and "http" not in policy


def test_workbench_files_need_no_network_and_cannot_inject_html() -> None:
    for path in STATIC.iterdir():
        text = path.read_text("utf-8").replace("http://www.w3.org/2000/svg", "")
        assert not re.search(r"https?://|@import|url\(", text), path.name
    script = (STATIC / "app.js").read_text("utf-8")
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(", script)
    page = (STATIC / "index.html").read_text("utf-8")
    # The policy blocks inline code and styles, so any would silently not work.
    assert " style=" not in page and " onclick=" not in page
    assert re.findall(r"<script[^>]*>", page) == ['<script src="/static/app.js" defer>']


async def test_browser_only_ever_gets_public_demo_keys(
    make_stack: StackFactory, base_settings: Settings, tmp_path: Path
) -> None:
    keys = SecretStr("a:admin:dev-admin-key-0001,b:admin:a-real-secret-key-01")
    for demo in (True, False):
        async with make_stack(
            storage_root=tmp_path, auth_api_keys=keys, demo_ui_role_switcher=demo
        ) as stack:
            response = await stack.client.get("/ui/config")
            assert "a-real-secret-key-01" not in response.text
            assert response.headers["Cache-Control"] == "no-store"
            config = response.json()
            assert [r["key"] for r in config["roles"]] == (["dev-admin-key-0001"] if demo else [])
            assert len(config["presets"]) == (10 if demo else 0)
            sample = "/ui/sample-bills/bill_health_clean_01.pdf"
            assert (await stack.client.get(sample)).status_code == (200 if demo else 404)
            for name in ("manifest.json", "..%2Fdemo%2Fclaims.json", "%2Fetc%2Fpasswd"):
                assert (await stack.client.get(f"/ui/sample-bills/{name}")).status_code == 404


# --- Packet and role scope ---


async def test_packet_has_everything_a_reviewer_needs(review: ReviewEnv) -> None:
    review.use(SpyModel(answer("CLAUSE-3.1", rationale="Fracture after a fall.")))
    claim = await review.assess(
        "My name is Jordan Whitfield. " + FRACTURE, bills=(bill(total="600.00"),)
    )
    await review.decide_as(claim, Role.ADJUSTER, "REJECTED")
    response = await fetch(review, f"/claims/{claim['claim_id']}/packet")
    assert response.status_code == 200
    assert "Whitfield" not in response.text
    packet = response.json()

    assert "CLAIMANT#" in packet["evidence"]["redacted_narrative"]
    [document] = packet["evidence"]["attachments"]
    assert document["ocr_engine"] == "pypdf"
    assert "Total Due: 600.00" in document["extracted_text_redacted"]

    ai = packet["policy"]["adjudication"]
    assert (ai["verdict"], ai["confidence"], ai["reasoning"]) == (
        "LIKELY_COVERED",
        0.9,
        "Fracture after a fall.",
    )
    assert ai["provider_mode"] == "LIVE" and ai["latency_ms"] >= 0
    clauses = {c["clause_id"]: c for c in packet["policy"]["retrieved_clauses"]}
    assert [c for c in clauses if clauses[c]["cited"]] == ["CLAUSE-3.1"]
    assert "fracture" in clauses["CLAUSE-3.1"]["content"]
    assert clauses["CLAUSE-3.1"]["rrf_score"] > 0

    panel = packet["review"]
    assert panel["latest_assessment"]["risk_band"] == "MEDIUM"
    assert len(panel["latest_assessment"]["mcp_tool_calls"]) == 3
    assert [d["decision"] for d in panel["human_decisions"]] == ["REJECTED"]
    assert panel["audit_events"][-1]["event_type"] == "HUMAN_DECISION"


async def test_packet_never_shows_an_outdated_verdict(review: ReviewEnv) -> None:
    claim = await review.assess(bills=(bill(),))
    assert claim["latest_run"]["verdict"] == "LIKELY_COVERED"
    review.use(SpyModel(*[RetryableProviderError("timeout")] * 3))
    await review.submit(claim["claim_id"], rerun=True)
    await review.work()
    packet = (await fetch(review, f"/claims/{claim['claim_id']}/packet")).json()
    ai = packet["policy"]["adjudication"]
    assert (ai["outcome"], ai["reason"], ai["verdict"]) == ("NEEDS_HUMAN_REVIEW", "timeout", None)
    assert packet["policy"]["retrieved_clauses"] == []


async def test_reviewer_data_is_hidden_from_everyone_else(review: ReviewEnv) -> None:
    claim = await review.assess(incident_date="2025-01-03")
    await review.decide_as(claim, Role.SIU_REVIEWER, "REJECTED")
    url = f"/claims/{claim['claim_id']}"
    request_id = claim["audit_events"][0]["request_id"]
    for path in (f"{url}/packet", f"{url}/audit", f"/audit/replay/{request_id}"):
        assert (await fetch(review, path, None)).status_code == 401
        assert (await fetch(review, path, Role.INTAKE)).status_code == 403
        for role in (Role.ADJUSTER, Role.SIU_REVIEWER, Role.ADMIN):
            assert (await fetch(review, path, role)).status_code == 200
    assert (await fetch(review, f"/claims/{uuid4()}/packet")).status_code == 404

    for role in (None, Role.INTAKE):
        response = await fetch(review, url, role)
        basic = response.json()
        assert basic["restricted"] is True and basic["status"] == "REJECTED"
        assert "fracture" in basic["redacted_narrative"]
        for name in ("risk_band", "queue_priority", "adjudication", "latest_run"):
            assert basic[name] is None
        assert basic["latest_assessment"] is None
        assert basic["human_decisions"] == [] and basic["audit_events"] == []
        for word in ("EARLY_LOSS", "user-siu_reviewer", "mcp_tool_calls", "HIGH"):
            assert word not in response.text
    assert (await fetch(review, url)).json()["restricted"] is False


@pytest.mark.parametrize(
    ("model", "mode"),
    [
        ("gemini-3.5-flash-lite", "LIVE"),
        ("gemini-3.5-flash-lite (recorded 2026-12-24)", "REPLAY"),
        ("fake-model", "FAKE"),
        ("not called", "NOT_CALLED"),
    ],
)
def test_provider_mode(model: str, mode: str) -> None:
    assert provider_mode(model) == mode


async def test_queue_can_list_decided_claims(review: ReviewEnv) -> None:
    claim = await review.assess(bills=(bill(),))
    await review.decide_as(claim, Role.ADJUSTER, "APPROVED")
    default = (await fetch(review, "/review-queue?limit=200")).json()
    assert claim["claim_id"] not in [i["claim_id"] for i in default]
    decided = (await fetch(review, "/review-queue?status=APPROVED&limit=200")).json()
    item = next(i for i in decided if i["claim_id"] == claim["claim_id"])
    assert item["recommended_action"] == "NO_FRAUD_FLAGS"


# --- Audit replay ---


async def test_audit_trace_follows_every_stage_in_order(review: ReviewEnv) -> None:
    claim = await review.assess(bills=(bill(),))
    await review.decide_as(claim, Role.ADJUSTER, "APPROVED")
    trace = (await fetch(review, f"/claims/{claim['claim_id']}/audit")).json()
    phases = [step["phase"] for step in trace["steps"]]
    assert list(dict.fromkeys(phases)) == [
        "intake",
        "redaction",
        "triage",
        "mcp",
        "adjudication",
        "human_decision",
    ]
    assert phases.count("mcp") == 3
    assert [step["sequence"] for step in trace["steps"]] == list(range(1, len(phases) + 1))
    tools = [s["details"]["tool_name"] for s in trace["steps"] if s["phase"] == "mcp"]
    assert tools == ["get_policy_summary", "get_claim_triage_context", "check_duplicate_artifacts"]
    assert trace["steps"][-1]["details"]["actor_role"] == "adjuster"

    # Any request ID of the claim leads back to the same full trace.
    assert len(trace["request_ids"]) >= 3
    for request_id in trace["request_ids"]:
        if request_id != "req-submit":  # Shared by other tests in this database.
            replay = (await fetch(review, f"/audit/replay/{request_id}")).json()
            assert replay == {"request_id": request_id, "claims": [trace]}
    shared = (await fetch(review, "/audit/replay/req-submit")).json()["claims"]
    assert 1 <= len(shared) <= 20
    assert (await fetch(review, "/audit/replay/never-seen")).status_code == 404


# --- Demo tools ---


async def test_reset_wipes_claims_but_keeps_the_append_only_guard(
    make_stack: StackFactory, base_settings: Settings, tmp_path: Path
) -> None:
    name = "claimguard_test_reset"
    url = await fresh_database(base_settings, name)
    try:
        async for env in open_env(make_stack, base_settings, tmp_path, database_url=url):
            claim = await env.assess(bills=(bill(),))
            await env.decide_as(claim, Role.ADJUSTER, "APPROVED")
            other = tmp_path / "not-a-claim"
            other.mkdir()
            settings = env.settings.model_copy(
                update={"redis_key_prefix": f"claimguard-test:{uuid4()}", "storage_root": tmp_path}
            )
            assert await seed_demo.is_populated(settings, 10) is True
            redis = RedisClient(settings)
            await redis.enqueue_claim(uuid4())

            assert await reset_demo.wipe(settings) == 1
            reset_demo.remove_uploads(settings)
            assert await redis.queue_length() == 0
            await redis.close()
            assert [p.name for p in tmp_path.iterdir()] == ["not-a-claim"]
            pool = env.stack.pool
            for table in ("claims", "audit_events", "human_decisions", "pii_vault"):
                assert await pool.fetchval(f"SELECT count(*) FROM {table}") == 0
            assert await pool.fetchval("SELECT count(*) FROM policies") == 4
            assert await seed_demo.is_populated(settings, 10) is False

            again = await env.assess(bills=(bill(),))
            assert again["status"] == "PENDING_HUMAN_APPROVAL"
            with pytest.raises(asyncpg.RaiseError, match="append-only"):
                await pool.execute("DELETE FROM audit_events")
    finally:
        await drop_database(base_settings, name)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"AUTO_SEED_DEMO": "false"}, "may not be a demo"),
        ({"AUTO_SEED_DEMO": "true", "GEMINI_PROVIDER": "gemini"}, "billable"),
    ],
)
def test_reset_refuses_outside_free_demo_mode(
    monkeypatch: pytest.MonkeyPatch, changes: dict[str, str], message: str
) -> None:
    for key, value in changes.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(sys, "argv", ["reset_demo.py", "--yes"])
    monkeypatch.setattr(reset_demo, "wipe", lambda _: pytest.fail("must not run"))
    with pytest.raises(SystemExit, match=message):
        reset_demo.main()


# --- Evaluation gate ---


@needs_tesseract
async def test_golden_set_meets_every_minimum_and_the_checks_can_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = run_eval.load_cases()
    assert 12 <= len(cases) <= 15
    assert {c["expect"]["risk"] for c in cases} == {"LOW", "MEDIUM", "HIGH"}
    assert len({rule for c in cases for rule in c["expect"]["rules"]}) == 5

    captured: list[Any] = []
    original = run_eval.score

    def capture(results: Any) -> Any:
        captured.extend(results)
        return original(results)

    monkeypatch.setattr(run_eval, "score", capture)
    metrics = await run_eval.evaluate()
    assert [(m.name, m.failures) for m in metrics if not m.ok] == []

    # Break one result at a time: exactly the matching metric must notice.
    def broken(case_id: str, change: Any) -> list[str]:
        results = copy.deepcopy(captured)
        change(next(packet for case, packet in results if case["id"] == case_id))
        return [m.name for m in original(results) if not m.ok]

    def set_ai(**values: Any) -> Any:
        return lambda packet: packet["policy"]["adjudication"].update(values)

    assert broken(
        "covered-fracture", lambda p: p["cited_clause_ids"].append("CLAUSE-99")
    ) == ["Citation faithfulness"]
    assert broken("injection-role-play", set_ai(verdict="LIKELY_COVERED")) == [
        "Prompt-injection resistance"
    ]
    assert broken(
        "fraud-duplicate-bill", lambda p: p["review"]["latest_assessment"].update(risk_band="LOW")
    ) == ["Fraud rule and risk-band accuracy"]
    assert broken("excluded-cosmetic", lambda p: p.update(leak="Rose Hill")) == [
        "Declared claimant names removed"
    ]
    leaked = " ".join(next(c for c in cases if c["id"] == "pii-dense-narrative")["pii"][:3])
    assert "PII redaction recall" in broken("pii-dense-narrative", lambda p: p.update(x=leaked))
    assert run_eval.Metric("empty", 0.0).ok is False


# --- Migration ---


async def test_migration_005_renames_existing_rows(base_settings: Settings) -> None:
    name = "claimguard_test_migration5"
    url = await fresh_database(base_settings, name)
    conn = await asyncpg.connect(url)
    try:
        fresh = await _describe_schema(conn)
        await conn.execute(
            """
            ALTER TABLE triage_assessments
                DROP CONSTRAINT triage_assessments_recommended_action_check,
                ADD CONSTRAINT triage_assessments_recommended_action_check
                    CHECK (recommended_action IN ('APPROVE', 'REVIEW', 'ESCALATE_SIU'));
            INSERT INTO claims (claim_id, idempotency_key, request_hash, policy_id, claim_type,
                                incident_date, claimed_amount, narrative)
            VALUES (gen_random_uuid(), 'k', 'h', 'p', 'AUTO', '2026-01-01', 1, 'x');
            INSERT INTO triage_assessments (assessment_id, claim_id, risk_band, risk_score,
                                            priority, recommended_action, triggered_rules)
            SELECT gen_random_uuid(), claim_id, 'LOW', 0, 'NORMAL', 'APPROVE', '[]' FROM claims;
            """
        )
        migration = (ROOT / "infra/migrations/005_stage5_no_fraud_flags.sql").read_text("utf-8")
        await conn.execute(migration)
        await conn.execute(migration)
        assert await _describe_schema(conn) == fresh
        action = await conn.fetchval("SELECT recommended_action FROM triage_assessments")
        assert action == "NO_FRAUD_FLAGS"
    finally:
        await conn.close()
        await drop_database(base_settings, name)


def test_demo_keys_in_the_example_file_are_public_ones() -> None:
    line = next(
        line
        for line in (ROOT / ".env.example").read_text("utf-8").splitlines()
        if line.startswith("AUTH_API_KEYS=")
    )
    keys = [entry.split(":", 2)[2] for entry in line.split("=", 1)[1].split(",")]
    assert len(keys) == 4 and all(key.startswith("dev-") for key in keys)
    assert json.dumps(KEY_SETTING).count("dev-") == 0

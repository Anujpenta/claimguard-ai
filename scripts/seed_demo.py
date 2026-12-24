"""Load the policies and demo claims through the running API, then show the results.

The worker does this by itself when AUTO_SEED_DEMO=true and the database is empty. By hand:
  docker compose run --rm tests python scripts/seed_demo.py [--rerun] [--live] [--if-empty]

Safe to repeat: existing demo claims are shown, not duplicated. --rerun assesses them again,
except those that a person has already decided. Every claim ends up waiting for human approval.
--live is required with GEMINI_PROVIDER=gemini, because every claim is then a billable call.

The expected risk levels assume that no other claim uses the demo bills: a bill used twice is
flagged as a duplicate. For a clean start, use scripts/reset_demo.py.
"""

import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import seed_policies

from claimguard import db
from claimguard.config import Settings

ROOT = Path(__file__).resolve().parents[1]
API_URL = os.getenv("DEMO_API_URL", "http://api:8000")
API_START_SECONDS = 90
DECISION_SECONDS = 120
IN_PROGRESS = ("PENDING", "QUEUED_FOR_PROCESSING", "SUBMITTED")


def call(client: httpx.Client, method: str, url: str, **kwargs: Any) -> httpx.Response:
    """Send a request, waiting for the API to start and whenever its rate limit asks us to."""
    deadline = time.monotonic() + API_START_SECONDS
    while True:
        try:
            response = client.request(method, url, **kwargs)
        except httpx.TransportError:
            if time.monotonic() > deadline:
                raise
            time.sleep(1)
            continue
        if response.status_code != 429:
            return response
        time.sleep(int(response.headers["Retry-After"]))


def submit(client: httpx.Client, item: dict[str, Any], rerun: bool) -> str:
    # Edited demo claims get a new key instead of a 409.
    digest = hashlib.sha256(json.dumps(item["claim"], sort_keys=True).encode()).hexdigest()[:8]
    key = f"demo-{item['id']}-{digest}"
    created = call(client, "POST", "/claims", json=item["claim"], headers={"Idempotency-Key": key})
    created.raise_for_status()
    claim_id = str(created.json()["claim_id"])
    url = f"/claims/{claim_id}"
    if "bill" in item:
        data = (ROOT / "fixtures/bills" / item["bill"]).read_bytes()
        files = {"file": (item["bill"], data)}
        call(client, "POST", f"{url}/attachments", files=files).raise_for_status()
    submitted = call(client, "POST", f"{url}/submit", params={"rerun": str(rerun).lower()})
    if submitted.status_code != 409:  # 409: already decided in an earlier run.
        submitted.raise_for_status()
    return claim_id


def wait(client: httpx.Client, claim_id: str) -> None:
    deadline = time.monotonic() + DECISION_SECONDS
    while call(client, "GET", f"/claims/{claim_id}").json()["status"] in IN_PROGRESS:
        if time.monotonic() > deadline:
            sys.exit(f"{claim_id} not assessed in time; see: docker compose logs worker")
        time.sleep(0.5)


async def is_populated(settings: Settings, expected: int) -> bool:
    """True if all demo claims exist, or if there is anything else that seeding could disturb."""
    pool = await db.create_pool(settings.database_url)
    try:
        demo, other = await pool.fetchrow(
            """
            SELECT count(*) FILTER (WHERE idempotency_key LIKE 'demo-%'),
                   count(*) FILTER (WHERE idempotency_key NOT LIKE 'demo-%') FROM claims
            """
        )
        return bool(demo >= expected or other)
    finally:
        await pool.close()


async def report(settings: Settings, items: list[tuple[dict[str, Any], str]]) -> int:
    """Print every result. Returns how many differ from what the demo expects."""
    # Read from the database: the API shows fraud results only to reviewers.
    pool = await db.create_pool(settings.database_url)
    surprises = 0
    try:
        for number, (item, claim_id) in enumerate(items, start=1):
            found = await db.get_packet(pool, UUID(claim_id))
            assert found is not None
            view, _, run = found
            outcome = next(
                (e["details"] for e in reversed(view.events) if "status" in e["details"]
                 and e["stage"] == "adjudication"), {},
            )  # fmt: skip
            hits = view.latest_assessment["triggered_rules"] if view.latest_assessment else []
            rules = ", ".join(hit["rule"] for hit in hits)
            verdict = run["verdict"] if run else None
            expect = item["expect"]
            matches = (
                expect["status"] == outcome.get("status")
                and expect.get("verdict") in (None, verdict)
                and expect["risk"] == view.claim["risk_band"]
            )
            surprises += not matches
            print(f"\n{number:>2}. {item['title']}")
            print(f"    Claim:    {claim_id}")
            print(f"    Risk:     {view.claim['risk_band']}" + (f" ({rules})" if rules else ""))
            reason = f" ({outcome['reason']})" if outcome.get("reason") else ""
            print(f"    AI check: {outcome.get('status')}{reason}")
            if run:
                print(f"    Verdict:  {verdict}  {', '.join(run['cited_clause_ids'])}")
                print(f"    Model:    {run['model_name']}")
            print(f"    Status:   {view.claim['status']}")
            if not matches:
                print(f"    UNEXPECTED: the demo expects {expect}")
    finally:
        await pool.close()
    return surprises


def main(*flags: str) -> int:
    settings = Settings()  # type: ignore[call-arg]
    if settings.gemini_provider == "gemini" and "--live" not in flags:
        sys.exit("GEMINI_PROVIDER=gemini makes billable calls. Use replay, or add --live.")
    demo = json.loads((ROOT / "fixtures/demo/claims.json").read_text("utf-8"))["claims"]
    if "--if-empty" in flags and asyncio.run(is_populated(settings, len(demo))):
        print("Claims already exist; nothing to do.")
        return 0
    asyncio.run(seed_policies.main())
    with httpx.Client(base_url=API_URL, timeout=30, headers={"X-Client-ID": "demo"}) as client:
        items = [(item, submit(client, item, "--rerun" in flags)) for item in demo]
        for _, claim_id in items:
            wait(client, claim_id)
    surprises = asyncio.run(report(settings, items))
    print(f"\n{len(demo) - surprises} of {len(demo)} claims gave the expected result.")
    return 1 if surprises else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))

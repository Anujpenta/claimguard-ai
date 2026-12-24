"""Load the policies and demo claims through the running API, then show the results.

Usage: docker compose run --rm tests python scripts/seed_demo.py [--rerun] [--live]

Safe to repeat: existing demo claims are shown, not duplicated. --rerun assesses them again,
except those that a person has already decided. Every claim ends up waiting for human approval.
The expected risk levels assume that no other claim uses the demo bills: a bill used twice is
flagged as a duplicate. For a clean start, run: docker compose down -v
--live is required with GEMINI_PROVIDER=gemini, because every claim is then a billable call.
"""

import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import seed_policies

from claimguard.config import Settings

ROOT = Path(__file__).resolve().parents[1]
API_URL = os.getenv("DEMO_API_URL", "http://api:8000")
WAIT_SECONDS = 90


def call(client: httpx.Client, method: str, url: str, **kwargs: Any) -> httpx.Response:
    """Send a request, waiting whenever the API's rate limit asks us to."""
    while True:
        response = client.request(method, url, **kwargs)
        if response.status_code != 429:
            return response
        time.sleep(int(response.headers["Retry-After"]))


def load(client: httpx.Client, item: dict[str, Any], rerun: bool) -> dict[str, Any]:
    # Edited demo claims get a new key instead of a 409.
    digest = hashlib.sha256(json.dumps(item["claim"], sort_keys=True).encode()).hexdigest()[:8]
    key = f"demo-{item['id']}-{digest}"
    created = call(client, "POST", "/claims", json=item["claim"], headers={"Idempotency-Key": key})
    created.raise_for_status()
    url = f"/claims/{created.json()['claim_id']}"
    if "bill" in item:
        data = (ROOT / "fixtures/bills" / item["bill"]).read_bytes()
        call(
            client, "POST", f"{url}/attachments", files={"file": (item["bill"], data)}
        ).raise_for_status()
    submitted = call(client, "POST", f"{url}/submit", params={"rerun": str(rerun).lower()})
    if submitted.status_code != 409:  # 409: already decided in an earlier run.
        submitted.raise_for_status()

    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        claim: dict[str, Any] = call(client, "GET", url).json()
        if claim["status"] not in ("PENDING", "QUEUED_FOR_PROCESSING", "SUBMITTED"):
            if claim["latest_assessment"] is None and not rerun:
                return load(client, item, rerun=True)  # Decided before Stage 4 added triage.
            return claim
        time.sleep(0.5)
    sys.exit(f"{item['id']} not decided in {WAIT_SECONDS} s; see: docker compose logs worker")


def main() -> None:
    settings = Settings()  # type: ignore[call-arg]
    if settings.gemini_provider == "gemini" and "--live" not in sys.argv:
        sys.exit("GEMINI_PROVIDER=gemini makes billable calls. Use replay, or add --live.")
    asyncio.run(seed_policies.main())

    demo = json.loads((ROOT / "fixtures/demo/claims.json").read_text("utf-8"))["claims"]
    surprises = 0
    with httpx.Client(base_url=API_URL, timeout=30, headers={"X-Client-ID": "demo"}) as client:
        for number, item in enumerate(demo, start=1):
            claim = load(client, item, "--rerun" in sys.argv)
            run = claim["latest_run"] or {}
            outcome = claim["adjudication"] or {}
            triage = claim["latest_assessment"] or {}
            expect = item["expect"]
            matches = (
                expect["status"] == outcome.get("outcome")
                and expect.get("verdict") in (None, run.get("verdict"))
                and expect["risk"] == claim["risk_band"]
            )
            surprises += not matches
            print(f"\n{number:>2}. {item['title']}")
            print(f"    Claim:    {claim['claim_id']}")
            rules = ", ".join(hit["rule"] for hit in triage.get("triggered_rules", []))
            print(f"    Risk:     {claim['risk_band']}" + (f" ({rules})" if rules else ""))
            reason = f" ({outcome['reason']})" if outcome.get("reason") else ""
            print(f"    AI check: {outcome.get('outcome')}{reason}")
            if run:
                print(f"    Verdict:  {run['verdict']}  {', '.join(run['cited_clause_ids'])}")
                print(f"    Model:    {run['model_name']}")
            print(f"    Status:   {claim['status']}")
            if not matches:
                print(f"    UNEXPECTED: the demo expects {expect}")
    print(f"\n{len(demo) - surprises} of {len(demo)} claims gave the expected result.")
    sys.exit(1 if surprises else 0)


if __name__ == "__main__":
    main()

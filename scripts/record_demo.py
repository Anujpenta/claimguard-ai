"""Record real Gemini replies for the demo claims. Makes billable calls, once.

Usage: docker compose run --rm tests python scripts/record_demo.py [--embeddings-only]

Only missing recordings are fetched, so repeating it is free unless the claims, policies, prompt or
model changed. To record everything again, delete fixtures/recordings/gemini.json first. Works in a
temporary database and never touches the development one.
"""

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import asyncpg
import httpx
from pydantic import SecretStr

from claimguard.api.main import create_app
from claimguard.config import Settings
from claimguard.rag.adjudicator import AdjudicationService, GeminiModel, ModelReply
from claimguard.rag.chunker import load_policy
from claimguard.rag.embeddings import GeminiEmbedder, ProviderError, build_http
from claimguard.rag.recordings import Recordings, ReplayEmbedder, ReplayModel
from claimguard.rag.retriever import index_policy
from claimguard.storage import AttachmentStorage
from claimguard.vault import Vault
from claimguard.workers.intake_worker import RedactionPipeline, process_one

ROOT = Path(__file__).resolve().parents[1]
DATABASE = "claimguard_recording"
RECORDER_KEY = "recorder-only-key-0001"


class NoModel:
    model_name = "none"

    async def generate(self, system: str, payload: dict[str, Any]) -> ModelReply:
        raise ProviderError("embeddings_only")


async def main() -> None:
    settings = Settings(gemini_provider="gemini")  # type: ignore[call-arg]
    http = build_http(settings)
    if http is None:
        sys.exit("GEMINI_API_KEY is not set in .env")
    recordings = Recordings(settings.recordings_path)
    before = len(recordings.embeddings), len(recordings.answers)
    embedder = ReplayEmbedder(
        recordings,
        settings.gemini_embedding_model,
        GeminiEmbedder(http, settings.gemini_embedding_model),
    )
    model = ReplayModel(
        recordings,
        settings.gemini_model,
        NoModel()
        if "--embeddings-only" in sys.argv
        else GeminiModel(http, settings.gemini_model, settings.gemini_thinking_level),
    )
    admin = await asyncpg.connect(settings.database_url)
    try:
        await admin.execute(f"DROP DATABASE IF EXISTS {DATABASE} WITH (FORCE)")
        await admin.execute(f"CREATE DATABASE {DATABASE}")
        await run_claims(settings, embedder, model)
    finally:
        recordings.save()
        await admin.execute(f"DROP DATABASE IF EXISTS {DATABASE} WITH (FORCE)")
        await admin.close()
    print(
        f"New recordings: {len(recordings.embeddings) - before[0]} embeddings, "
        f"{len(recordings.answers) - before[1]} answers"
    )


async def run_claims(settings: Settings, embedder: ReplayEmbedder, model: ReplayModel) -> None:
    demo = json.loads((ROOT / "fixtures/demo/claims.json").read_text("utf-8"))["claims"]
    url = urlunsplit(urlsplit(settings.database_url)._replace(path=f"/{DATABASE}"))
    with tempfile.TemporaryDirectory() as storage:
        settings = settings.model_copy(
            update={
                "database_url": url,
                "redis_key_prefix": f"claimguard-recording:{uuid4()}",
                "storage_root": Path(storage),
                "rate_limit_capacity": 1000,
                "log_level": "ERROR",
                "auth_api_keys": SecretStr(f"recorder:admin:{RECORDER_KEY}"),
            }
        )
        conn = await asyncpg.connect(url)
        try:
            await conn.execute((ROOT / "infra/init.sql").read_text("utf-8"))
            for path in sorted((ROOT / "fixtures/policies").glob("*.md")):
                await index_policy(conn, load_policy(path), embedder)
        finally:
            await conn.close()

        vault = Vault("recording-only-pepper-0123456789-abcdef")
        pipeline = RedactionPipeline(vault, AttachmentStorage(settings.storage_root))
        service = AdjudicationService(vault, embedder, model, settings)
        app = create_app(settings)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://recording",
                headers={"X-API-Key": RECORDER_KEY},
            ) as client,
        ):
            for item in demo:
                response = await client.post(
                    "/claims", json=item["claim"], headers={"Idempotency-Key": item["id"]}
                )
                response.raise_for_status()
                claim_id = response.json()["claim_id"]
                if "bill" in item:
                    data = (ROOT / "fixtures/bills" / item["bill"]).read_bytes()
                    files = {"file": (item["bill"], data)}
                    uploaded = await client.post(f"/claims/{claim_id}/attachments", files=files)
                    uploaded.raise_for_status()
                (await client.post(f"/claims/{claim_id}/submit")).raise_for_status()
                while await app.state.redis.queue_length():
                    await process_one(
                        app.state.pool, app.state.redis, pipeline, service, timeout_seconds=1
                    )
                claim = (await client.get(f"/claims/{claim_id}")).json()
                run = claim["latest_run"] or {}
                details = claim["audit_events"][-1]["details"]
                print(
                    f"{item['id']}: {claim['status']} {run.get('verdict')} "
                    f"{run.get('cited_clause_ids')} {details.get('reason') or details.get('gate')} "
                    f"${float(run.get('estimated_cost_usd') or 0):.5f}\n    {run.get('rationale')}"
                )


if __name__ == "__main__":
    asyncio.run(main())

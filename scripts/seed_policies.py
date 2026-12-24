"""Load fixtures/policies/ into the database. Safe to repeat.

Usage: docker compose run --rm tests python scripts/seed_policies.py

Run it again after changing GEMINI_PROVIDER or GEMINI_EMBEDDING_MODEL: vectors from different
models are not comparable, and claims go to human review until the policies are re-indexed.
"""

import asyncio
import sys
from pathlib import Path

import asyncpg

from claimguard.config import Settings
from claimguard.rag.chunker import load_policy
from claimguard.rag.embeddings import build_embedder
from claimguard.rag.retriever import index_policy

POLICIES = Path(__file__).resolve().parents[1] / "fixtures" / "policies"


async def main() -> None:
    settings = Settings()  # type: ignore[call-arg]
    embedder = build_embedder(settings)
    if embedder is None:
        sys.exit("GEMINI_PROVIDER=gemini needs GEMINI_API_KEY in .env")
    conn = await asyncpg.connect(settings.database_url)
    try:
        for path in sorted(POLICIES.glob("*.md")):
            document = load_policy(path)
            count = await index_policy(conn, document, embedder)
            print(f"{path.name}: {', '.join(document.policy_ids)} ({count} chunks)")
    finally:
        await conn.close()
    print(f"Embedding model: {embedder.model_name}")


if __name__ == "__main__":
    asyncio.run(main())

"""Policy indexing, and hybrid retrieval with Reciprocal Rank Fusion (RRF)."""

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID, uuid5

import asyncpg
from asyncpg.pool import PoolConnectionProxy

from claimguard.rag.chunker import PolicyDocument
from claimguard.rag.embeddings import Embedder, with_retries

_NAMESPACE = UUID("6f0f3f0a-3f6e-4f5c-9a55-0f1f3c1f9d7e")
_CANDIDATES = 20

# RRF scores depend only on rank, so they cannot say whether a match is any good. The similarity
# threshold does that; RRF decides the order.
_HYBRID_SQL = """
WITH query AS (
    SELECT $2::text::vector(768) AS embedding,
           -- Match any word: a narrative never contains every word of a clause.
           replace(plainto_tsquery('english', $3)::text, '&', '|')::tsquery AS words
),
dense AS (
    SELECT chunk_id, row_number() OVER (ORDER BY distance, chunk_id) AS position
    FROM (
        SELECT c.chunk_id, c.embedding <=> (SELECT embedding FROM query) AS distance
        FROM policy_chunks c
        WHERE c.policy_id = $1 AND c.embedding_model = $4
        ORDER BY c.embedding <=> (SELECT embedding FROM query)
        LIMIT $5
    ) nearest
),
lexical AS (
    SELECT c.chunk_id,
           row_number() OVER (ORDER BY ts_rank_cd(c.tsv, q.words) DESC, c.chunk_id) AS position
    FROM policy_chunks c, query q
    WHERE c.policy_id = $1 AND c.embedding_model = $4 AND c.tsv @@ q.words
    ORDER BY position
    LIMIT $5
),
fused AS (
    SELECT chunk_id, sum(1.0 / (60 + position)) AS score
    FROM (SELECT * FROM dense UNION ALL SELECT * FROM lexical) ranked
    GROUP BY chunk_id
)
SELECT c.chunk_id, c.clause_id, c.section_title, c.content,
       fused.score::float8 AS score, (1 - (c.embedding <=> q.embedding))::float8 AS similarity
FROM fused JOIN policy_chunks c USING (chunk_id), query q
ORDER BY fused.score DESC, similarity DESC, c.clause_id
"""


class PolicyNotIndexed(Exception):
    """The policy has no chunks for the embedding model in use."""


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: UUID
    clause_id: str
    section_title: str
    content: str
    score: float
    similarity: float


async def retrieve(
    conn: PoolConnectionProxy,
    *,
    policy_id: str,
    query_text: str,
    query_embedding: Sequence[float],
    embedding_model: str,
    top_k: int,
    min_similarity: float,
) -> list[RetrievedChunk]:
    """Return the best clauses of one policy that also meet the similarity threshold."""
    # Without this, HNSW can return too few rows once other policies are filtered out.
    await conn.execute("SELECT set_config('hnsw.iterative_scan', 'strict_order', true)")
    rows = await conn.fetch(
        _HYBRID_SQL, policy_id, _literal(query_embedding), query_text, embedding_model, _CANDIDATES
    )
    if not rows:
        raise PolicyNotIndexed(policy_id)
    chunks = [RetrievedChunk(**dict(row)) for row in rows]
    return [chunk for chunk in chunks if chunk.similarity >= min_similarity][:top_k]


async def index_policy(
    conn: asyncpg.Connection | PoolConnectionProxy, document: PolicyDocument, embedder: Embedder
) -> int:
    """Insert or replace a policy document's chunks. Returns the number of chunks written."""
    vectors = await with_retries(
        lambda: embedder.embed_documents([f"{c.title}. {c.content}" for c in document.clauses])
    )
    async with conn.transaction():
        for policy_id in document.policy_ids:
            await conn.execute(
                """
                INSERT INTO policies (policy_id, product_type, version, effective_from,
                                      effective_to, title)
                VALUES ($1, $2, $3, $4, $5, $6)
                ON CONFLICT (policy_id) DO UPDATE SET
                    product_type = EXCLUDED.product_type, version = EXCLUDED.version,
                    effective_from = EXCLUDED.effective_from,
                    effective_to = EXCLUDED.effective_to, title = EXCLUDED.title
                """,
                policy_id,
                document.product_type,
                document.version,
                document.effective_from,
                document.effective_to,
                document.title,
            )
            await conn.execute("DELETE FROM policy_chunks WHERE policy_id = $1", policy_id)
            await conn.executemany(
                """
                INSERT INTO policy_chunks (chunk_id, policy_id, clause_id, section_title, content,
                                           embedding, embedding_model)
                VALUES ($1, $2, $3, $4, $5, $6::text::vector(768), $7)
                """,
                [
                    (
                        # The same clause text always gets the same ID, so past runs stay traceable.
                        uuid5(
                            _NAMESPACE,
                            "\0".join((policy_id, document.version, c.clause_id, c.content)),
                        ),
                        policy_id,
                        c.clause_id,
                        c.title,
                        c.content,
                        _literal(vector),
                        embedder.model_name,
                    )
                    for c, vector in zip(document.clauses, vectors, strict=True)
                ],
            )
    return len(document.clauses) * len(document.policy_ids)


def _literal(vector: Sequence[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in vector) + "]"

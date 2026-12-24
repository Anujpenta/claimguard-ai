-- Upgrades a Stage 2 database to Stage 3. Safe to run more than once.
-- Fresh volumes do not need it: infra/init.sql already includes these changes.
--
-- PowerShell:
--   Get-Content infra/migrations/003_stage3_rag.sql | docker compose exec -T postgres sh -c 'psql -v ON_ERROR_STOP=1 -U $POSTGRES_USER -d $POSTGRES_DB'
--
-- Then load the policies:
--   docker compose run --rm tests python scripts/seed_policies.py

BEGIN;

CREATE TABLE IF NOT EXISTS policies (
    policy_id      TEXT PRIMARY KEY,
    product_type   TEXT NOT NULL CHECK (product_type IN ('HEALTH', 'AUTO', 'LIFE')),
    version        TEXT NOT NULL,
    effective_from DATE NOT NULL,
    effective_to   DATE,
    title          TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE', 'RETIRED')),
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- claims.policy_id deliberately has no foreign key: it is checked on submit, and claims
-- received before Stage 3 may name policies that were never loaded.
CREATE TABLE IF NOT EXISTS policy_chunks (
    chunk_id        UUID PRIMARY KEY,
    policy_id       TEXT NOT NULL REFERENCES policies(policy_id) ON DELETE CASCADE,
    clause_id       TEXT NOT NULL,
    section_title   TEXT NOT NULL,
    content         TEXT NOT NULL,
    tsv             TSVECTOR GENERATED ALWAYS AS (
                        setweight(to_tsvector('english', section_title), 'A')
                        || setweight(to_tsvector('english', content), 'B')
                    ) STORED,
    embedding       vector(768) NOT NULL,
    -- Vectors from different models are not comparable, so retrieval filters on this.
    embedding_model TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (policy_id, clause_id)
);

CREATE INDEX IF NOT EXISTS idx_policy_chunks_embedding
    ON policy_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_policy_chunks_tsv ON policy_chunks USING gin (tsv);

-- One row per completed adjudication. Verdicts are recommendations, never payouts or denials.
CREATE TABLE IF NOT EXISTS adjudication_runs (
    run_id                UUID PRIMARY KEY,
    claim_id              UUID NOT NULL REFERENCES claims(claim_id),
    request_id            TEXT NOT NULL,
    policy_id             TEXT NOT NULL,
    model_name            TEXT NOT NULL,
    prompt_version        TEXT NOT NULL,
    verdict               TEXT NOT NULL,
    confidence            NUMERIC(4, 3) NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    cited_clause_ids      TEXT[] NOT NULL,
    -- Not a foreign key: re-indexing a policy replaces its chunks.
    retrieved_chunk_ids   UUID[] NOT NULL,
    evidence_sufficient   BOOLEAN NOT NULL,
    latency_ms            INTEGER NOT NULL,
    input_tokens          INTEGER NOT NULL,
    output_tokens         INTEGER NOT NULL,
    estimated_cost_usd    NUMERIC(12, 6) NOT NULL,
    raw_response_redacted JSONB NOT NULL,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_adjudication_runs_claim ON adjudication_runs (claim_id, created_at);

ALTER TABLE claims ADD COLUMN IF NOT EXISTS submitted_at TIMESTAMPTZ;
ALTER TABLE claims ADD COLUMN IF NOT EXISTS latest_run_id UUID REFERENCES adjudication_runs(run_id);
-- RAW name, held only until the worker moves it to pii_vault: the API has no vault key.
ALTER TABLE claims ADD COLUMN IF NOT EXISTS claimant_name TEXT;

COMMIT;

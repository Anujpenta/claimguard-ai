CREATE EXTENSION IF NOT EXISTS vector;

-- narrative holds RAW intake text only until the worker moves it to pii_vault, and
-- attachment_refs stays raw. Never log them or pass them to prompts or embeddings;
-- use redacted_narrative instead.
CREATE TABLE claims (
    claim_id        UUID PRIMARY KEY,
    idempotency_key TEXT UNIQUE NOT NULL,
    request_hash    TEXT NOT NULL,
    policy_id       TEXT NOT NULL,
    claim_type      TEXT NOT NULL CHECK (claim_type IN ('HEALTH', 'AUTO', 'LIFE', 'GENERAL')),
    incident_date   DATE NOT NULL,
    claimed_amount  NUMERIC(12, 2) NOT NULL CHECK (claimed_amount > 0),
    narrative       TEXT NOT NULL,
    attachment_refs JSONB NOT NULL DEFAULT '[]'::jsonb,
    status          TEXT NOT NULL DEFAULT 'PENDING',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    redacted_narrative TEXT,
    redaction_summary  JSONB NOT NULL DEFAULT '{}'::jsonb,
    pii_vaulted_at     TIMESTAMPTZ
);

CREATE TABLE audit_events (
    event_id   BIGSERIAL PRIMARY KEY,
    claim_id   UUID NOT NULL REFERENCES claims(claim_id) ON DELETE CASCADE,
    request_id TEXT NOT NULL,
    stage      TEXT NOT NULL,
    event_type TEXT NOT NULL,
    details    JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_claims_policy_id ON claims (policy_id);
CREATE INDEX idx_claims_status ON claims (status);
CREATE INDEX idx_audit_events_claim_created ON audit_events (claim_id, created_at);

-- Keep the statements below in step with infra/migrations/002_stage2_vault.sql.
CREATE TABLE IF NOT EXISTS claim_attachments (
    attachment_id           UUID PRIMARY KEY,
    claim_id                UUID NOT NULL REFERENCES claims(claim_id) ON DELETE CASCADE,
    -- Generated name. The uploaded name is discarded because it may contain PII.
    filename                TEXT NOT NULL,
    content_type            TEXT NOT NULL,
    sha256                  TEXT NOT NULL,
    -- Path relative to STORAGE_ROOT.
    storage_uri             TEXT NOT NULL,
    extracted_text_redacted TEXT,
    -- NULL until processed; 'failed' if no text could be extracted.
    ocr_engine              TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (claim_id, sha256)
);

-- Raw text and individual PII values, encrypted by the worker. Only the worker has the key.
CREATE TABLE IF NOT EXISTS pii_vault (
    vault_id        BIGSERIAL PRIMARY KEY,
    claim_id        UUID NOT NULL REFERENCES claims(claim_id) ON DELETE CASCADE,
    -- 'narrative' or 'attachment:<attachment_id>'
    scope           TEXT NOT NULL,
    token           TEXT NOT NULL,
    entity_type     TEXT NOT NULL,
    -- Keyed, per-claim HMAC: equal values in different claims do not match.
    value_hash      TEXT NOT NULL,
    -- '<version>:<base64 of nonce + AES-256-GCM ciphertext>'
    encrypted_value TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (claim_id, scope, token)
);

CREATE INDEX IF NOT EXISTS idx_claims_unvaulted ON claims (created_at) WHERE pii_vaulted_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_attachments_unprocessed
    ON claim_attachments (claim_id) WHERE ocr_engine IS NULL;

-- Keep the statements below in step with infra/migrations/003_stage3_rag.sql.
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

-- Keep the statements below in step with infra/migrations/004_stage4_triage_rbac.sql
-- and 005_stage5_no_fraud_flags.sql.
CREATE TABLE IF NOT EXISTS triage_assessments (
    assessment_id      UUID PRIMARY KEY,
    claim_id           UUID NOT NULL REFERENCES claims(claim_id),
    -- Set once Gemini has answered: triage runs first.
    run_id             UUID REFERENCES adjudication_runs(run_id),
    risk_band          TEXT NOT NULL CHECK (risk_band IN ('LOW', 'MEDIUM', 'HIGH')),
    risk_score         INTEGER NOT NULL,
    priority           TEXT NOT NULL CHECK (priority IN ('NORMAL', 'ELEVATED', 'URGENT')),
    -- Reflects fraud risk only, not whether the policy covers the claim.
    recommended_action TEXT NOT NULL
        CHECK (recommended_action IN ('NO_FRAUD_FLAGS', 'REVIEW', 'ESCALATE_SIU')),
    triggered_rules    JSONB NOT NULL,
    mcp_tool_calls     JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS human_decisions (
    decision_id     UUID PRIMARY KEY,
    claim_id        UUID NOT NULL REFERENCES claims(claim_id),
    assessment_id   UUID REFERENCES triage_assessments(assessment_id),
    actor_id        TEXT NOT NULL,
    actor_role      TEXT NOT NULL,
    decision        TEXT NOT NULL CHECK (decision IN ('APPROVED', 'REJECTED', 'ESCALATED_TO_SIU')),
    approved_amount NUMERIC(12, 2),
    rationale       TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_triage_assessments_claim ON triage_assessments (claim_id, created_at);
CREATE INDEX IF NOT EXISTS idx_human_decisions_claim ON human_decisions (claim_id, created_at);
-- For duplicate checks across claims.
CREATE INDEX IF NOT EXISTS idx_claims_policy_incident ON claims (policy_id, incident_date);

ALTER TABLE claims ADD COLUMN IF NOT EXISTS risk_band TEXT;
ALTER TABLE claims ADD COLUMN IF NOT EXISTS queue_priority TEXT;
ALTER TABLE claims ADD COLUMN IF NOT EXISTS latest_assessment_id UUID
    REFERENCES triage_assessments(assessment_id);

-- Enforce append-only. This also blocks deleting a claim, because the cascade above
-- would have to erase its audit trail.
CREATE FUNCTION reject_audit_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION '% is append-only (% blocked)', TG_TABLE_NAME, TG_OP;
END;
$$;

CREATE TRIGGER audit_events_append_only
    BEFORE UPDATE OR DELETE OR TRUNCATE ON audit_events
    FOR EACH STATEMENT EXECUTE FUNCTION reject_audit_mutation();

CREATE OR REPLACE TRIGGER human_decisions_append_only
    BEFORE UPDATE OR DELETE OR TRUNCATE ON human_decisions
    FOR EACH STATEMENT EXECUTE FUNCTION reject_audit_mutation();

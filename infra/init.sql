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

-- Enforce append-only. This also blocks deleting a claim, because the cascade above
-- would have to erase its audit trail.
CREATE FUNCTION reject_audit_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'audit_events is append-only (% blocked)', TG_OP;
END;
$$;

CREATE TRIGGER audit_events_append_only
    BEFORE UPDATE OR DELETE OR TRUNCATE ON audit_events
    FOR EACH STATEMENT EXECUTE FUNCTION reject_audit_mutation();

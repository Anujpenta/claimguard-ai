-- Upgrades a Stage 1 database to Stage 2. Safe to run more than once.
-- Fresh volumes do not need it: infra/init.sql already includes these changes.
--
-- PowerShell:
--   Get-Content infra/migrations/002_stage2_vault.sql | docker compose exec -T postgres sh -c 'psql -v ON_ERROR_STOP=1 -U $POSTGRES_USER -d $POSTGRES_DB'
--
-- Afterwards the worker redacts and vaults existing claims by itself when it is idle.

BEGIN;

ALTER TABLE claims ADD COLUMN IF NOT EXISTS redacted_narrative TEXT;
ALTER TABLE claims ADD COLUMN IF NOT EXISTS redaction_summary JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE claims ADD COLUMN IF NOT EXISTS pii_vaulted_at TIMESTAMPTZ;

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

COMMIT;

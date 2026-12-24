-- Upgrades a Stage 3 database to Stage 4. Safe to run more than once.
-- Fresh volumes do not need it: infra/init.sql already includes these changes.
--
-- PowerShell:
--   Get-Content infra/migrations/004_stage4_triage_rbac.sql | docker compose exec -T postgres sh -c 'psql -v ON_ERROR_STOP=1 -U $POSTGRES_USER -d $POSTGRES_DB'
--
-- Claims decided before this upgrade have no risk band and are not in the review queue. Send
-- them through triage with: POST /claims/{claim_id}/submit?rerun=true

BEGIN;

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
        CHECK (recommended_action IN ('APPROVE', 'REVIEW', 'ESCALATE_SIU')),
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

-- The same function now guards two tables, so its message names the table.
CREATE OR REPLACE FUNCTION reject_audit_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION '% is append-only (% blocked)', TG_TABLE_NAME, TG_OP;
END;
$$;

CREATE OR REPLACE TRIGGER human_decisions_append_only
    BEFORE UPDATE OR DELETE OR TRUNCATE ON human_decisions
    FOR EACH STATEMENT EXECUTE FUNCTION reject_audit_mutation();

COMMIT;

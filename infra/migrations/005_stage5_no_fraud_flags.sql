-- Upgrades a Stage 4 database to Stage 5. Safe to run more than once.
-- Fresh volumes do not need it: infra/init.sql already includes this change.
--
-- PowerShell:
--   Get-Content infra/migrations/005_stage5_no_fraud_flags.sql | docker compose exec -T postgres sh -c 'psql -v ON_ERROR_STOP=1 -U $POSTGRES_USER -d $POSTGRES_DB'
--
-- "APPROVE" read as advice to pay, but it only ever meant that no fraud rule had fired.

BEGIN;

ALTER TABLE triage_assessments
    DROP CONSTRAINT IF EXISTS triage_assessments_recommended_action_check;
UPDATE triage_assessments SET recommended_action = 'NO_FRAUD_FLAGS'
WHERE recommended_action = 'APPROVE';
ALTER TABLE triage_assessments
    ADD CONSTRAINT triage_assessments_recommended_action_check
    CHECK (recommended_action IN ('NO_FRAUD_FLAGS', 'REVIEW', 'ESCALATE_SIU'));

COMMIT;

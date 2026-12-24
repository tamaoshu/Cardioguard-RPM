-- Idempotent migration: add alert event grouping columns to clinical_alerts.
-- Safe to run repeatedly on an existing PostgreSQL volume without deleting data.

BEGIN;

ALTER TABLE clinical_alerts
    ADD COLUMN IF NOT EXISTS last_triggered_at TIMESTAMP WITH TIME ZONE,
    ADD COLUMN IF NOT EXISTS trigger_count INT NOT NULL DEFAULT 1,
    ADD COLUMN IF NOT EXISTS max_confidence DOUBLE PRECISION;

UPDATE clinical_alerts
SET last_triggered_at = COALESCE(last_triggered_at, created_at, CURRENT_TIMESTAMP),
    max_confidence = COALESCE(max_confidence, confidence)
WHERE last_triggered_at IS NULL OR max_confidence IS NULL;

ALTER TABLE clinical_alerts
    ALTER COLUMN last_triggered_at SET DEFAULT CURRENT_TIMESTAMP,
    ALTER COLUMN last_triggered_at SET NOT NULL,
    ALTER COLUMN trigger_count SET DEFAULT 1,
    ALTER COLUMN trigger_count SET NOT NULL,
    ALTER COLUMN max_confidence SET DEFAULT 0.0,
    ALTER COLUMN max_confidence SET NOT NULL;

CREATE INDEX IF NOT EXISTS idx_clinical_alerts_patient_last_triggered
    ON clinical_alerts (patient_id, last_triggered_at DESC);

COMMIT;

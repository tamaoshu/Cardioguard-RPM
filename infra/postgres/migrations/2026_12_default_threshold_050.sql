-- Optional migration: update existing patients still using the exact legacy default (0.70)
-- to the new B8 default threshold (0.50). Custom doctor-set thresholds are preserved.
-- Preview affected rows before applying:
--   SELECT id, telemetry_token, alert_threshold FROM patient_profiles WHERE alert_threshold = 0.70;

BEGIN;

ALTER TABLE patient_profiles
    ALTER COLUMN alert_threshold SET DEFAULT 0.50;

UPDATE patient_profiles
SET alert_threshold = 0.50
WHERE alert_threshold = 0.70;

COMMIT;

-- ─────────────────────────────────────────────────────────────────────────────
--  Real-Time Fraud Detection Pipeline — Database Schema
--  PostgreSQL 15+
--  Run: psql -U fraud_user -d fraud_detection -f schema.sql
-- ─────────────────────────────────────────────────────────────────────────────

-- Enable useful extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_trgm";   -- for fast text search

-- ── transactions ─────────────────────────────────────────────────────────────
-- Immutable append-only ledger of all processed transactions.
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id      TEXT            PRIMARY KEY,
    user_id             TEXT            NOT NULL,
    amount              NUMERIC(12, 2)  NOT NULL CHECK (amount > 0),
    merchant            TEXT,
    merchant_category   TEXT,
    location            TEXT,
    latitude            DOUBLE PRECISION,
    longitude           DOUBLE PRECISION,
    device              TEXT,
    device_fingerprint  TEXT,
    ip_address          TEXT,
    timestamp           TIMESTAMPTZ     NOT NULL,
    ingested_at         TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_transactions_user_id
    ON transactions (user_id);
CREATE INDEX IF NOT EXISTS idx_transactions_timestamp
    ON transactions (timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_transactions_amount
    ON transactions (amount);


-- ── fraud_predictions ─────────────────────────────────────────────────────────
-- One record per transaction; stores the model's output and feature snapshot.
CREATE TABLE IF NOT EXISTS fraud_predictions (
    prediction_id       UUID            PRIMARY KEY DEFAULT gen_random_uuid(),
    transaction_id      TEXT            NOT NULL REFERENCES transactions (transaction_id),
    fraud_probability   NUMERIC(6, 5)   NOT NULL CHECK (fraud_probability BETWEEN 0 AND 1),
    model_version       TEXT            NOT NULL,
    risk_level          TEXT            NOT NULL
                            CHECK (risk_level IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
    features            JSONB,
    predicted_at        TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_predictions_transaction_id
    ON fraud_predictions (transaction_id);
CREATE INDEX IF NOT EXISTS idx_predictions_risk_level
    ON fraud_predictions (risk_level) WHERE risk_level IN ('HIGH', 'CRITICAL');
CREATE INDEX IF NOT EXISTS idx_predictions_fraud_probability
    ON fraud_predictions (fraud_probability DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_predicted_at
    ON fraud_predictions (predicted_at DESC);


-- ── fraud_alerts ──────────────────────────────────────────────────────────────
-- Subset of predictions that crossed the threshold and triggered notifications.
CREATE TABLE IF NOT EXISTS fraud_alerts (
    alert_id            UUID            PRIMARY KEY DEFAULT gen_random_uuid(),
    transaction_id      TEXT            NOT NULL REFERENCES transactions (transaction_id),
    fraud_score         NUMERIC(6, 5)   NOT NULL,
    risk_level          TEXT            NOT NULL
                            CHECK (risk_level IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
    notified_channels   TEXT[]          DEFAULT '{}',
    created_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    resolved_at         TIMESTAMPTZ,
    is_false_positive   BOOLEAN         NOT NULL DEFAULT FALSE,
    analyst_notes       TEXT
);

CREATE INDEX IF NOT EXISTS idx_alerts_transaction_id
    ON fraud_alerts (transaction_id);
CREATE INDEX IF NOT EXISTS idx_alerts_created_at
    ON fraud_alerts (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_unresolved
    ON fraud_alerts (created_at DESC) WHERE resolved_at IS NULL;


-- ── model_registry_metadata ───────────────────────────────────────────────────
-- Lightweight local mirror of MLflow model version metadata for dashboards.
CREATE TABLE IF NOT EXISTS model_registry_metadata (
    id              SERIAL          PRIMARY KEY,
    model_name      TEXT            NOT NULL,
    model_version   TEXT            NOT NULL,
    stage           TEXT            NOT NULL,  -- None | Staging | Production | Archived
    auc_roc         NUMERIC(6, 5),
    auc_pr          NUMERIC(6, 5),
    precision_score NUMERIC(6, 5),
    recall_score    NUMERIC(6, 5),
    f1_score        NUMERIC(6, 5),
    registered_at   TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    UNIQUE (model_name, model_version)
);


-- ── dashboard_stats (materialised view) ──────────────────────────────────────
-- Pre-aggregated stats refreshed every minute by Airflow.
CREATE MATERIALIZED VIEW IF NOT EXISTS dashboard_stats AS
SELECT
    DATE_TRUNC('minute', fp.predicted_at)   AS minute_bucket,
    COUNT(*)                                AS total_predictions,
    SUM(CASE WHEN fp.risk_level IN ('HIGH', 'CRITICAL') THEN 1 ELSE 0 END)
                                            AS high_risk_count,
    AVG(fp.fraud_probability)               AS avg_fraud_score,
    AVG(t.amount)                           AS avg_amount
FROM
    fraud_predictions fp
    JOIN transactions t ON t.transaction_id = fp.transaction_id
GROUP BY 1
ORDER BY 1 DESC
WITH DATA;

CREATE UNIQUE INDEX IF NOT EXISTS idx_dashboard_stats_minute
    ON dashboard_stats (minute_bucket);


-- ── Useful views for dashboards ───────────────────────────────────────────────
CREATE OR REPLACE VIEW v_recent_alerts AS
SELECT
    fa.alert_id,
    fa.transaction_id,
    fa.fraud_score,
    fa.risk_level,
    fa.created_at,
    fa.is_false_positive,
    t.user_id,
    t.amount,
    t.merchant,
    t.merchant_category,
    t.location,
    t.device
FROM
    fraud_alerts fa
    JOIN transactions t ON t.transaction_id = fa.transaction_id
WHERE
    fa.created_at >= NOW() - INTERVAL '24 hours'
ORDER BY
    fa.created_at DESC;


CREATE OR REPLACE VIEW v_fraud_rate_hourly AS
SELECT
    DATE_TRUNC('hour', fp.predicted_at)        AS hour,
    COUNT(*)                                    AS total,
    SUM(CASE WHEN fp.fraud_probability >= 0.75 THEN 1 ELSE 0 END)
                                                AS fraud_count,
    ROUND(
        SUM(CASE WHEN fp.fraud_probability >= 0.75 THEN 1 ELSE 0 END)::NUMERIC
        / NULLIF(COUNT(*), 0) * 100, 4
    )                                           AS fraud_rate_pct
FROM
    fraud_predictions fp
WHERE
    fp.predicted_at >= NOW() - INTERVAL '7 days'
GROUP BY 1
ORDER BY 1 DESC;

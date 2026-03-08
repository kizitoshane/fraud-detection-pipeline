"""
monitoring/prometheus_metrics.py
──────────────────────────────────
Custom Prometheus metrics definitions shared across all pipeline services.
Import this module to access the registry of metrics.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, Summary

# ── Transaction counters ───────────────────────────────────────────────────────
TRANSACTIONS_CONSUMED = Counter(
    "fraud_transactions_consumed_total",
    "Total transactions consumed from Kafka",
)
TRANSACTIONS_SCORED = Counter(
    "fraud_transactions_scored_total",
    "Total transactions scored by the model or rule engine",
    ["model_type"],  # xgboost | rule_engine
)

# ── Fraud metrics ──────────────────────────────────────────────────────────────
FRAUD_DETECTED = Counter(
    "fraud_detected_total",
    "Total transactions classified as fraud",
    ["risk_level"],
)
ALERTS_DISPATCHED = Counter(
    "fraud_alerts_dispatched_total",
    "Total alerts dispatched to notification channels",
    ["channel", "risk_level"],
)
ALERTS_DEDUPLICATED = Counter(
    "fraud_alerts_deduplicated_total",
    "Alerts skipped due to Redis deduplication",
)

# ── Latency histograms ─────────────────────────────────────────────────────────
MODEL_INFERENCE_LATENCY = Histogram(
    "fraud_model_inference_latency_seconds",
    "Model inference time per transaction",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5, 1.0],
)
FEATURE_COMPUTATION_LATENCY = Histogram(
    "fraud_feature_computation_latency_seconds",
    "Feature engineering time per transaction",
    buckets=[0.0005, 0.001, 0.005, 0.01, 0.05],
)
DB_WRITE_LATENCY = Histogram(
    "fraud_db_write_latency_seconds",
    "Database batch write latency",
    buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
)
ALERT_DISPATCH_LATENCY = Histogram(
    "fraud_alert_dispatch_latency_seconds",
    "End-to-end alert dispatch latency",
    buckets=[0.05, 0.1, 0.5, 1.0, 5.0],
)

# ── Gauges ─────────────────────────────────────────────────────────────────────
FRAUD_RATE_GAUGE = Gauge(
    "fraud_rate_ratio",
    "Rolling fraud rate (1h window) as a ratio",
)
KAFKA_CONSUMER_LAG = Gauge(
    "fraud_kafka_consumer_lag",
    "Kafka consumer group lag for scored topic",
    ["topic", "partition"],
)
MODEL_AUC_GAUGE = Gauge(
    "fraud_model_auc_roc",
    "Current production model AUC-ROC",
)
ACTIVE_USERS_30M = Gauge(
    "fraud_active_users_30m",
    "Number of unique users seen in the last 30 minutes",
)

# ── Redis metrics ──────────────────────────────────────────────────────────────
REDIS_PROFILE_HITS = Counter(
    "fraud_redis_profile_cache_hits_total",
    "Redis user profile cache hits",
)
REDIS_PROFILE_MISSES = Counter(
    "fraud_redis_profile_cache_misses_total",
    "Redis user profile cache misses (new user)",
)

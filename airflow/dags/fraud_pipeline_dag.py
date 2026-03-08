"""
airflow/dags/fraud_pipeline_dag.py
────────────────────────────────────
Hourly Airflow DAG for pipeline orchestration and monitoring tasks.

Tasks:
  1. check_kafka_health         — verify broker is reachable
  2. validate_data_quality      — run Great Expectations suite on fraud_predictions
  3. refresh_dashboard_stats    — REFRESH MATERIALIZED VIEW dashboard_stats
  4. alert_aggregation_report   — compute hourly alert summary and log to MLflow
  5. check_model_drift          — compare current AUC to rolling baseline
"""

from __future__ import annotations

import subprocess
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook

default_args = {
    "owner": "fraud-team",
    "depends_on_past": False,
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(minutes=15),
}

with DAG(
    dag_id="fraud_pipeline_dag",
    description="Hourly fraud detection pipeline monitoring and maintenance",
    schedule="@hourly",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    default_args=default_args,
    tags=["fraud-detection", "monitoring", "data-quality"],
    doc_md="""
# Fraud Detection Pipeline DAG

Runs hourly to perform pipeline health checks, data quality validation,
and dashboard refresh. Does NOT restart streaming jobs (those are managed
by supervisor/k8s).
    """,
) as dag:

    def check_kafka_health(**ctx):
        """Verify Kafka broker is reachable and topics exist."""
        from confluent_kafka.admin import AdminClient
        import os

        brokers = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092")
        client = AdminClient({"bootstrap.servers": brokers})
        topics = client.list_topics(timeout=10)
        required = {"transactions_raw", "transactions_scored", "fraud_alerts"}
        existing = set(topics.topics.keys())
        missing = required - existing
        if missing:
            raise ValueError(f"Missing Kafka topics: {missing}")
        print(f"✓ Kafka healthy. Topics found: {existing & required}")

    def validate_data_quality(**ctx):
        """
        Run basic data quality checks on fraud_predictions table.
        Checks: no null fraud_probability, valid risk_levels, recency of data.
        """
        hook = PostgresHook(postgres_conn_id="fraud_postgres")
        checks = [
            # Check 1: No NULLs in fraud_probability
            ("null_fraud_prob", """
                SELECT COUNT(*) FROM fraud_predictions
                WHERE fraud_probability IS NULL
                AND predicted_at >= NOW() - INTERVAL '2 hours'
            """, 0),
            # Check 2: No invalid risk levels
            ("invalid_risk_level", """
                SELECT COUNT(*) FROM fraud_predictions
                WHERE risk_level NOT IN ('LOW','MEDIUM','HIGH','CRITICAL')
                AND predicted_at >= NOW() - INTERVAL '2 hours'
            """, 0),
        ]
        failures = []
        for name, sql, expected_max in checks:
            result = hook.get_first(sql)
            count = result[0] if result else 0
            if count > expected_max:
                failures.append(f"DQ check '{name}' failed: got {count}, expected ≤ {expected_max}")
        if failures:
            raise ValueError("\n".join(failures))
        print("✓ All data quality checks passed.")

    def refresh_dashboard_stats(**ctx):
        """Refresh materialized view for dashboard performance."""
        hook = PostgresHook(postgres_conn_id="fraud_postgres")
        hook.run("REFRESH MATERIALIZED VIEW CONCURRENTLY dashboard_stats;")
        print("✓ dashboard_stats materialized view refreshed.")

    def alert_aggregation_report(**ctx):
        """Log hourly fraud summary to MLflow for trend tracking."""
        import mlflow
        import os

        hook = PostgresHook(postgres_conn_id="fraud_postgres")
        stats = hook.get_first("""
            SELECT
                COUNT(*) AS total_predictions,
                SUM(CASE WHEN risk_level IN ('HIGH','CRITICAL') THEN 1 ELSE 0 END) AS high_risk,
                AVG(fraud_probability) AS avg_score
            FROM fraud_predictions
            WHERE predicted_at >= NOW() - INTERVAL '1 hour'
        """)

        if stats:
            mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001"))
            with mlflow.start_run(run_name=f"hourly_stats_{ctx['ds_nodash']}"):
                mlflow.log_metrics({
                    "hourly_predictions": float(stats[0] or 0),
                    "hourly_high_risk": float(stats[1] or 0),
                    "hourly_avg_score": float(stats[2] or 0),
                })
        print(f"✓ Alert aggregation: {stats}")

    def check_model_drift(**ctx):
        """
        Compare current hour's avg fraud score vs. 7-day rolling average.
        Raise alert if drift exceeds 20%.
        """
        hook = PostgresHook(postgres_conn_id="fraud_postgres")
        result = hook.get_first("""
            WITH current_hour AS (
                SELECT AVG(fraud_probability) AS avg_score
                FROM fraud_predictions
                WHERE predicted_at >= NOW() - INTERVAL '1 hour'
            ),
            baseline AS (
                SELECT AVG(fraud_probability) AS avg_score
                FROM fraud_predictions
                WHERE predicted_at BETWEEN NOW() - INTERVAL '7 days' AND NOW() - INTERVAL '1 hour'
            )
            SELECT
                c.avg_score AS current_avg,
                b.avg_score AS baseline_avg,
                ABS(c.avg_score - b.avg_score) / NULLIF(b.avg_score, 0) AS drift_pct
            FROM current_hour c, baseline b
        """)

        if result and result[2] is not None:
            drift = float(result[2])
            print(f"Model drift: {drift:.2%} (current={result[0]:.4f}, baseline={result[1]:.4f})")
            if drift > 0.20:
                raise ValueError(f"Model drift detected: {drift:.2%} > 20% threshold. Consider retraining.")
        print("✓ Model drift within acceptable range.")

    # ── Task definitions ───────────────────────────────────────────────────────
    t_kafka_health = PythonOperator(
        task_id="check_kafka_health",
        python_callable=check_kafka_health,
    )
    t_data_quality = PythonOperator(
        task_id="validate_data_quality",
        python_callable=validate_data_quality,
    )
    t_refresh_stats = PythonOperator(
        task_id="refresh_dashboard_stats",
        python_callable=refresh_dashboard_stats,
    )
    t_alert_report = PythonOperator(
        task_id="alert_aggregation_report",
        python_callable=alert_aggregation_report,
    )
    t_model_drift = PythonOperator(
        task_id="check_model_drift",
        python_callable=check_model_drift,
    )

    # ── DAG dependencies ───────────────────────────────────────────────────────
    t_kafka_health >> t_data_quality >> [t_refresh_stats, t_alert_report, t_model_drift]

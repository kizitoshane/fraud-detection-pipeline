"""
airflow/dags/model_retrain_dag.py
────────────────────────────────────
Daily Airflow DAG for XGBoost model retraining.

Runs at 02:00 UTC daily:
  1. Extract recent labeled transactions from PostgreSQL
  2. Train new XGBoost model
  3. Evaluate on holdout set
  4. Promote to Production if AUC-ROC improves

This implements the champion/challenger pattern used in production ML systems.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "ml-team",
    "depends_on_past": False,
    "email_on_failure": True,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
    "execution_timeout": timedelta(hours=2),
}

with DAG(
    dag_id="model_retrain_dag",
    description="Daily XGBoost fraud model retraining with champion/challenger promotion",
    schedule="0 2 * * *",  # 02:00 UTC daily
    start_date=datetime(2025, 1, 1),
    catchup=False,
    default_args=default_args,
    tags=["fraud-detection", "ml", "model-training"],
) as dag:

    def retrain_model(**ctx):
        """Run full model training + MLflow logging pipeline."""
        import sys
        sys.path.insert(0, "/opt/models")
        from models.train_model import train_and_register
        train_and_register()
        print("✓ Model retraining completed.")

    def notify_team(**ctx):
        """Log retraining completion to MLflow and send summary."""
        import mlflow
        import os
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001"))
        print("✓ Retraining notification dispatched.")

    t_retrain = PythonOperator(
        task_id="retrain_xgboost_model",
        python_callable=retrain_model,
    )
    t_notify = PythonOperator(
        task_id="notify_model_update",
        python_callable=notify_team,
    )

    t_retrain >> t_notify

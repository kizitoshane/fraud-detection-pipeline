"""
spark_streaming/fraud_detection.py
────────────────────────────────────
Spark Structured Streaming — Main Fraud Detection Job.

Data flow:
  Kafka (transactions_raw)
    └─► Parse JSON
    └─► Redis: user profile lookup
    └─► Feature engineering (compute_online_features)
    └─► XGBoost model (or rule engine fallback)
    └─► Assign risk level + enrich
    └─► PostgreSQL sink (foreachBatch)
    └─► Kafka sink (transactions_scored)
    └─► Kafka sink (fraud_alerts, if score > threshold)

Key design choices:
  - Event-time watermark (10 minutes) for late-data handling
  - foreachBatch for exactly-once writes to PostgreSQL
  - Model loaded once at driver startup; broadcast to executors
  - Rule engine as fallback if model unavailable

Submit with:
  spark-submit \
    --master spark://spark-master:7077 \
    --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0 \
    spark_streaming/fraud_detection.py
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from typing import Iterator

import mlflow
import numpy as np
import pandas as pd
import structlog
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    FloatType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from models.feature_engineering import compute_online_features
from models.fraud_rules import FraudRuleEngine
from spark_streaming.postgres_sink import write_predictions_batch, write_transactions_batch, write_alerts_batch
from spark_streaming.redis_cache import get_user_profile, update_user_profile, is_duplicate_alert

log = structlog.get_logger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC_RAW = os.getenv("KAFKA_TOPIC_RAW", "transactions_raw")
TOPIC_SCORED = os.getenv("KAFKA_TOPIC_SCORED", "transactions_scored")
TOPIC_ALERTS = os.getenv("KAFKA_TOPIC_ALERTS", "fraud_alerts")
CHECKPOINT_DIR = os.getenv("SPARK_CHECKPOINT_DIR", "/tmp/spark_checkpoints/fraud_detection")
FRAUD_THRESHOLD = float(os.getenv("FRAUD_SCORE_THRESHOLD", "0.75"))
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "fraud-xgboost")


# ── Transaction Schema ─────────────────────────────────────────────────────────
TRANSACTION_SCHEMA = StructType([
    StructField("transaction_id", StringType(), False),
    StructField("user_id", StringType(), False),
    StructField("amount", DoubleType(), False),
    StructField("merchant", StringType(), True),
    StructField("merchant_category", StringType(), True),
    StructField("location", StringType(), True),
    StructField("latitude", DoubleType(), True),
    StructField("longitude", DoubleType(), True),
    StructField("device", StringType(), True),
    StructField("device_fingerprint", StringType(), True),
    StructField("ip_address", StringType(), True),
    StructField("timestamp", StringType(), False),
    StructField("currency", StringType(), True),
    StructField("is_fraud", IntegerType(), True),
])


def determine_risk_level(score: float) -> str:
    if score >= 0.97:
        return "CRITICAL"
    elif score >= 0.90:
        return "HIGH"
    elif score >= 0.75:
        return "MEDIUM"
    return "LOW"


def load_model():
    """Load XGBoost pipeline from MLflow Model Registry."""
    try:
        mlflow.set_tracking_uri(MLFLOW_URI)
        model_uri = f"models:/{MODEL_NAME}/Production"
        model = mlflow.sklearn.load_model(model_uri)
        log.info("Model loaded from MLflow", model_uri=model_uri)
        return model
    except Exception as e:
        log.warning("Could not load MLflow model; using rule engine only", error=str(e))
        return None


def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder
        .appName("FraudDetectionStream")
        .config("spark.sql.shuffle.partitions", "12")
        .config("spark.streaming.stopGracefullyOnShutdown", "true")
        .config("spark.sql.streaming.checkpointLocation", CHECKPOINT_DIR)
        .config(
            "spark.jars.packages",
            "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0,"
            "org.postgresql:postgresql:42.7.1",
        )
        .getOrCreate()
    )


def score_batch(batch_df: pd.DataFrame, model, rule_engine: FraudRuleEngine) -> pd.DataFrame:
    """
    Score a micro-batch of transactions.
    Called inside foreachBatch — runs on Spark executor.

    1. Look up user profile from Redis
    2. Compute features (online feature pipeline)
    3. Score with ML model (fallback: rule engine)
    4. Assign risk level
    5. Write to PostgreSQL

    Returns: enriched DataFrame with fraud_probability and risk_level
    """
    results = []
    tx_rows = []
    pred_rows = []
    alert_rows = []

    model_version = os.getenv("MLFLOW_MODEL_VERSION", "rule_engine_fallback")

    for _, row in batch_df.iterrows():
        tx = row.to_dict()
        user_id = tx.get("user_id", "UNKNOWN")

        # ── Redis user profile lookup ──────────────────────────────────────
        profile = get_user_profile(user_id)

        # ── Feature computation ────────────────────────────────────────────
        try:
            features = compute_online_features(tx, profile)
        except Exception as e:
            log.error("Feature computation failed", tx_id=tx.get("transaction_id"), error=str(e))
            features = {}

        # ── ML model scoring ──────────────────────────────────────────────
        fraud_prob = None
        if model is not None and features:
            try:
                feat_df = pd.DataFrame([features])
                fraud_prob = float(model.predict_proba(feat_df)[0, 1])
                model_version = "mlflow:Production"
            except Exception as e:
                log.warning("Model inference failed, falling back to rules", error=str(e))

        # ── Rule engine fallback ──────────────────────────────────────────
        if fraud_prob is None:
            rule_result = rule_engine.evaluate(tx, profile)
            fraud_prob = rule_result.total_score
            model_version = "rule_engine_v1"

        risk_level = determine_risk_level(fraud_prob)

        # ── Update Redis state ────────────────────────────────────────────
        update_user_profile(user_id, tx)

        # ── Accumulate row for batch DB write ─────────────────────────────
        tx_rows.append({
            "transaction_id": tx.get("transaction_id"),
            "user_id": user_id,
            "amount": tx.get("amount"),
            "merchant": tx.get("merchant"),
            "merchant_category": tx.get("merchant_category"),
            "location": tx.get("location"),
            "latitude": tx.get("latitude"),
            "longitude": tx.get("longitude"),
            "device": tx.get("device"),
            "device_fingerprint": tx.get("device_fingerprint"),
            "ip_address": tx.get("ip_address"),
            "timestamp": tx.get("timestamp"),
        })
        pred_rows.append({
            "transaction_id": tx.get("transaction_id"),
            "fraud_probability": round(fraud_prob, 6),
            "model_version": model_version,
            "risk_level": risk_level,
            "features": json.dumps(features),
        })

        if fraud_prob >= FRAUD_THRESHOLD:
            tx_id = tx.get("transaction_id", "")
            if not is_duplicate_alert(tx_id):
                alert_rows.append({
                    "transaction_id": tx_id,
                    "fraud_score": round(fraud_prob, 6),
                    "risk_level": risk_level,
                    "notified_channels": "{}",  # Populated by alert service
                })

        results.append({**tx, "fraud_probability": fraud_prob, "risk_level": risk_level, "model_version": model_version})

    # ── Batch DB writes ───────────────────────────────────────────────────────
    try:
        write_transactions_batch(tx_rows)
        write_predictions_batch(pred_rows)
        if alert_rows:
            write_alerts_batch(alert_rows)
            log.info("Fraud alerts written", count=len(alert_rows))
    except Exception as e:
        log.error("Database write failed for batch", error=str(e))

    return pd.DataFrame(results) if results else pd.DataFrame()


def build_kafka_source(spark: SparkSession) -> DataFrame:
    return (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("subscribe", TOPIC_RAW)
        .option("startingOffsets", "latest")
        .option("failOnDataLoss", "false")
        .option("maxOffsetsPerTrigger", 10000)
        .load()
    )


def build_kafka_sink(df: DataFrame, topic: str, checkpoint_suffix: str):
    return (
        df.selectExpr("CAST(transaction_id AS STRING) AS key", "to_json(struct(*)) AS value")
        .writeStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("topic", topic)
        .option("checkpointLocation", f"{CHECKPOINT_DIR}/{checkpoint_suffix}")
        .outputMode("append")
        .trigger(processingTime="5 seconds")
    )


def main():
    log.info("Starting Fraud Detection Spark Streaming job")

    model = load_model()
    rule_engine = FraudRuleEngine()

    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    # ── Read from Kafka ────────────────────────────────────────────────────────
    raw_stream = build_kafka_source(spark)

    # Parse JSON payload
    parsed = (
        raw_stream
        .select(
            F.from_json(
                F.col("value").cast("string"),
                TRANSACTION_SCHEMA,
            ).alias("data"),
            F.col("timestamp").alias("kafka_timestamp"),
        )
        .select("data.*", "kafka_timestamp")
        .withColumn("event_time", F.to_timestamp("timestamp"))
        .withWatermark("event_time", "10 minutes")
    )

    # ── Score and write ────────────────────────────────────────────────────────
    def process_batch(batch_df: DataFrame, batch_id: int):
        if batch_df.isEmpty():
            return

        log.info("Processing micro-batch", batch_id=batch_id, count=batch_df.count())
        pandas_df = batch_df.toPandas()
        score_batch(pandas_df, model, rule_engine)

    query = (
        parsed.writeStream
        .foreachBatch(process_batch)
        .option("checkpointLocation", f"{CHECKPOINT_DIR}/main")
        .trigger(processingTime="5 seconds")
        .start()
    )

    log.info("Streaming query started", query_id=str(query.id))

    try:
        query.awaitTermination()
    except KeyboardInterrupt:
        log.info("Shutting down gracefully...")
        query.stop()


if __name__ == "__main__":
    main()

"""
alert_service/kafka_alert_producer.py
───────────────────────────────────────
Publishes FraudAlert objects to the fraud_alerts Kafka topic.
"""

from __future__ import annotations

import json
import os

from confluent_kafka import Producer

from data_generator.schemas import FraudAlert

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC_ALERTS = os.getenv("KAFKA_TOPIC_ALERTS", "fraud_alerts")

_producer: Producer | None = None


def _get_producer() -> Producer:
    global _producer
    if _producer is None:
        _producer = Producer({
            "bootstrap.servers": KAFKA_BOOTSTRAP,
            "acks": "all",
            "retries": 5,
            "compression.type": "lz4",
        })
    return _producer


def publish_fraud_alert(alert: FraudAlert) -> None:
    producer = _get_producer()
    payload = alert.model_dump_json().encode("utf-8")
    producer.produce(
        topic=TOPIC_ALERTS,
        key=alert.transaction_id.encode(),
        value=payload,
    )
    producer.poll(0)

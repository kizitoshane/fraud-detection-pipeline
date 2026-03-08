"""
alert_service/alerter.py
──────────────────────────
High-level alert dispatcher — the orchestration layer above individual
notification channels.

Responsibilities:
  1. Consume from transactions_scored Kafka topic
  2. Filter transactions above fraud threshold
  3. Deduplicate via Redis (idempotency)
  4. Fan out alerts to all configured channels (Slack, email, Kafka)
  5. Update PostgreSQL fraud_alerts.notified_channels
  6. Emit Prometheus metrics
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from typing import Optional

import structlog
from confluent_kafka import Consumer, KafkaException
from prometheus_client import Counter, Histogram, start_http_server

from alert_service.kafka_alert_producer import publish_fraud_alert
from alert_service.slack_notifier import SlackNotifier
from alert_service.email_notifier import EmailNotifier
from data_generator.schemas import FraudAlert
from spark_streaming.redis_cache import is_duplicate_alert

log = structlog.get_logger(__name__)

# ── Prometheus ─────────────────────────────────────────────────────────────────
ALERTS_DISPATCHED = Counter(
    "fraud_alerts_dispatched_total",
    "Total fraud alerts dispatched",
    ["risk_level", "channel"],
)
ALERT_PROCESSING_TIME = Histogram(
    "fraud_alert_processing_seconds",
    "Time to process and dispatch a fraud alert",
    buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
)
DUPLICATE_ALERTS_SKIPPED = Counter(
    "fraud_alerts_duplicates_skipped_total",
    "Fraud alerts skipped due to deduplication",
)

FRAUD_THRESHOLD = float(os.getenv("FRAUD_SCORE_THRESHOLD", "0.75"))
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC_SCORED = os.getenv("KAFKA_TOPIC_SCORED", "transactions_scored")
CONSUMER_GROUP = "fraud-alert-service"


def make_consumer() -> Consumer:
    return Consumer({
        "bootstrap.servers": KAFKA_BOOTSTRAP,
        "group.id": CONSUMER_GROUP,
        "auto.offset.reset": "latest",
        "enable.auto.commit": False,
        "max.poll.interval.ms": 300000,
        "session.timeout.ms": 30000,
    })


class FraudAlertDispatcher:
    """Consumes scored transactions and dispatches alerts to all channels."""

    def __init__(self) -> None:
        self.slack = SlackNotifier() if os.getenv("SLACK_WEBHOOK_URL") else None
        self.email = EmailNotifier() if os.getenv("ALERT_EMAIL_USER") else None
        self._stop = threading.Event()

    def dispatch(self, scored_tx: dict) -> list[str]:
        """
        Dispatch alert to all configured channels.
        Returns list of channels that were successfully notified.
        """
        fraud_score = float(scored_tx.get("fraud_probability", 0))
        if fraud_score < FRAUD_THRESHOLD:
            return []

        tx_id = scored_tx.get("transaction_id", "UNKNOWN")

        # Idempotency guard
        if is_duplicate_alert(tx_id):
            DUPLICATE_ALERTS_SKIPPED.inc()
            log.debug("Duplicate alert skipped", tx_id=tx_id)
            return []

        risk_level = scored_tx.get("risk_level", "MEDIUM")
        alert = FraudAlert(
            transaction_id=tx_id,
            user_id=scored_tx.get("user_id", ""),
            fraud_score=fraud_score,
            risk_level=risk_level,
            merchant=scored_tx.get("merchant", ""),
            amount=float(scored_tx.get("amount", 0)),
            location=scored_tx.get("location", ""),
            created_at=datetime.now(tz=timezone.utc),
        )

        notified: list[str] = []

        # ── Kafka (always) ──────────────────────────────────────────────────
        try:
            publish_fraud_alert(alert)
            notified.append("kafka")
            ALERTS_DISPATCHED.labels(risk_level=risk_level, channel="kafka").inc()
        except Exception as e:
            log.error("Kafka alert publish failed", error=str(e))

        # ── Slack ───────────────────────────────────────────────────────────
        if self.slack:
            try:
                self.slack.send(alert)
                notified.append("slack")
                ALERTS_DISPATCHED.labels(risk_level=risk_level, channel="slack").inc()
            except Exception as e:
                log.error("Slack notification failed", error=str(e))

        # ── Email (only for HIGH / CRITICAL) ────────────────────────────────
        if self.email and risk_level in ("HIGH", "CRITICAL"):
            try:
                self.email.send(alert)
                notified.append("email")
                ALERTS_DISPATCHED.labels(risk_level=risk_level, channel="email").inc()
            except Exception as e:
                log.error("Email notification failed", error=str(e))

        log.info(
            "Fraud alert dispatched",
            tx_id=tx_id,
            score=round(fraud_score, 4),
            risk=risk_level,
            channels=notified,
        )
        return notified

    def run(self) -> None:
        """Main consumer loop — runs until stop signal."""
        consumer = make_consumer()
        consumer.subscribe([TOPIC_SCORED])

        log.info("Alert service started", topic=TOPIC_SCORED, threshold=FRAUD_THRESHOLD)

        try:
            while not self._stop.is_set():
                msg = consumer.poll(timeout=1.0)
                if msg is None:
                    continue
                if msg.error():
                    log.error("Kafka consumer error", error=str(msg.error()))
                    continue

                try:
                    with ALERT_PROCESSING_TIME.time():
                        payload = json.loads(msg.value().decode("utf-8"))
                        self.dispatch(payload)
                    consumer.commit(msg)
                except Exception as e:
                    log.error("Alert dispatch error", error=str(e))

        finally:
            consumer.close()
            log.info("Alert service stopped")

    def stop(self) -> None:
        self._stop.set()


if __name__ == "__main__":
    import signal

    start_http_server(int(os.getenv("METRICS_PORT", "8000")))
    dispatcher = FraudAlertDispatcher()

    def handle_signal(sig, frame):
        dispatcher.stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    dispatcher.run()

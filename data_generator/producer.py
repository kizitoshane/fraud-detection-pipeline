"""
data_generator/producer.py
───────────────────────────
High-throughput Kafka producer that simulates realistic credit card
transaction streams with configurable fraud injection patterns.

Fraud patterns injected:
  1. Large amount anomaly       — sudden high-value purchase
  2. High velocity              — multiple txns in short window
  3. Impossible travel          — location jump between transactions
  4. New device fingerprint     — device not seen before
  5. High-risk merchant         — ATM withdrawal, luxury goods, unknown

Design:
  - Uses confluent_kafka (librdkafka bindings) for high throughput
  - Rate-limited via token bucket algorithm (not naive sleep)
  - Prometheus metrics emitted on /metrics endpoint
  - Fully CLI-driven via click
"""

from __future__ import annotations

import json
import logging
import random
import signal
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import click
import structlog
from confluent_kafka import KafkaException, Producer
from faker import Faker
from prometheus_client import Counter, Gauge, Histogram, start_http_server

from data_generator.config import get_config
from data_generator.geolocation import CITIES, City, get_random_city
from data_generator.schemas import (
    DeviceType,
    MerchantCategory,
    Transaction,
    MERCHANT_RISK_SCORES,
)

# ── Logging ────────────────────────────────────────────────────────────────────
structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.dev.ConsoleRenderer(),
    ]
)
log = structlog.get_logger(__name__)

# ── Prometheus Metrics ─────────────────────────────────────────────────────────
TRANSACTIONS_PRODUCED = Counter(
    "generator_transactions_produced_total",
    "Total transactions produced to Kafka",
    ["fraud_label"],
)
KAFKA_PUBLISH_ERRORS = Counter(
    "generator_kafka_errors_total",
    "Total Kafka publish errors",
)
PUBLISH_LATENCY = Histogram(
    "generator_publish_latency_seconds",
    "Time to serialize and publish one transaction",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5],
)
CURRENT_TPS = Gauge("generator_current_tps", "Actual transactions per second")


# ── User Profile State ─────────────────────────────────────────────────────────
@dataclass
class UserProfile:
    """In-memory state for a synthetic user — drives realistic behavior."""

    user_id: str
    home_city: City
    avg_amount: float
    typical_merchants: list[MerchantCategory]
    known_devices: list[str]
    last_transaction_time: Optional[datetime] = None
    last_latitude: Optional[float] = None
    last_longitude: Optional[float] = None
    transaction_count: int = 0
    recent_window: deque = field(default_factory=lambda: deque(maxlen=20))


class UserProfileStore:
    """Manages a pool of synthetic user profiles."""

    def __init__(self, num_users: int, seed: int, fake: Faker) -> None:
        self.rng = random.Random(seed)
        self.fake = fake
        self.profiles: dict[str, UserProfile] = {}
        self._init_users(num_users)

    def _init_users(self, n: int) -> None:
        log.info("Initializing user profiles", count=n)
        for i in range(n):
            uid = f"U{str(i).zfill(6)}"
            home = self.rng.choice(CITIES)
            avg_amount = self.rng.lognormvariate(4.5, 0.8)  # ~log-normal spend
            merchants = self.rng.choices(list(MerchantCategory), k=self.rng.randint(2, 5))
            devices = [f"DEV-{uuid.uuid4().hex[:8].upper()}" for _ in range(self.rng.randint(1, 3))]
            self.profiles[uid] = UserProfile(
                user_id=uid,
                home_city=home,
                avg_amount=avg_amount,
                typical_merchants=merchants,
                known_devices=devices,
            )

    def get_random_user(self) -> UserProfile:
        uid = self.rng.choice(list(self.profiles.keys()))
        return self.profiles[uid]


# ── Token Bucket Rate Limiter ─────────────────────────────────────────────────
class TokenBucket:
    """
    Thread-safe token bucket for rate limiting.
    More accurate than sleep-based rate limiting at high TPS.
    """

    def __init__(self, rate: float) -> None:  # rate = tokens/second
        self._rate = rate
        self._tokens = rate
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def consume(self) -> float:
        """Block until a token is available. Returns wait time."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(self._rate, self._tokens + elapsed * self._rate)
            self._last_refill = now

            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return 0.0
            else:
                wait = (1.0 - self._tokens) / self._rate
                return wait

    def wait_for_token(self) -> None:
        wait = self.consume()
        if wait > 0:
            time.sleep(wait)


# ── Fraud Pattern Injectors ────────────────────────────────────────────────────
class FraudPatternInjector:
    """
    Injects realistic fraud patterns into otherwise legitimate transactions.
    Each pattern matches real-world fraud typologies.
    """

    def __init__(self, rng: random.Random, fake: Faker) -> None:
        self.rng = rng
        self.fake = fake

    def large_amount(self, profile: UserProfile) -> dict:
        """Sudden purchase 5-20x above user average."""
        multiplier = self.rng.uniform(5.0, 20.0)
        return {"amount": round(min(profile.avg_amount * multiplier, 9999.99), 2)}

    def high_risk_merchant(self) -> dict:
        """Use an ATM withdrawal or luxury goods merchant."""
        risky = [MerchantCategory.ATM_WITHDRAWAL, MerchantCategory.LUXURY_GOODS, MerchantCategory.UNKNOWN]
        return {"merchant_category": self.rng.choice(risky)}

    def new_device(self) -> dict:
        """Introduce an unknown device fingerprint."""
        return {"device_fingerprint": f"UNKNOWN-{uuid.uuid4().hex[:8].upper()}"}

    def impossible_travel(self, profile: UserProfile) -> dict:
        """Place transaction in a geographically distant city."""
        if profile.last_latitude is None:
            distant_city = self.rng.choice(CITIES)
        else:
            # Pick city that is far from last known location
            distances = []
            for city in CITIES:
                from data_generator.geolocation import haversine_distance_km
                d = haversine_distance_km(
                    profile.last_latitude, profile.last_longitude,
                    city.latitude, city.longitude,
                )
                distances.append((d, city))
            distances.sort(key=lambda x: -x[0])
            distant_city = distances[0][1]  # Most distant city

        return {
            "location": f"{distant_city.name}, {distant_city.country}",
            "latitude": distant_city.latitude,
            "longitude": distant_city.longitude,
        }

    def apply(self, profile: UserProfile, base: dict) -> dict:
        """
        Apply one or more fraud patterns to a base transaction dict.
        Patterns are selected probabilistically.
        """
        patterns = [
            (0.60, self.large_amount, [profile]),
            (0.40, self.high_risk_merchant, []),
            (0.35, self.new_device, []),
            (0.30, self.impossible_travel, [profile]),
        ]
        for prob, fn, args in patterns:
            if self.rng.random() < prob:
                updates = fn(*args)
                base.update(updates)
        return base


# ── Transaction Factory ────────────────────────────────────────────────────────
class TransactionFactory:
    """Builds validated Transaction objects for a given user profile."""

    def __init__(self, rng: random.Random, fake: Faker, fraud_injector: FraudPatternInjector) -> None:
        self.rng = rng
        self.fake = fake
        self.fraud_injector = fraud_injector

    def build(self, profile: UserProfile, inject_fraud: bool = False) -> Transaction:
        now = datetime.now(tz=timezone.utc)

        # Base legitimate transaction
        city = profile.home_city
        merchant_cat = self.rng.choice(profile.typical_merchants)
        amount = max(0.01, self.rng.lognormvariate(
            float.__mul__(profile.avg_amount ** 0.5, 1.0), 0.5
        ))
        amount = round(min(amount, 9999.99), 2)
        device = self.rng.choice(profile.known_devices)

        base = {
            "user_id": profile.user_id,
            "amount": amount,
            "merchant": self.fake.company()[:50],
            "merchant_category": merchant_cat,
            "location": f"{city.name}, {city.country}",
            "latitude": city.latitude + self.rng.uniform(-0.05, 0.05),
            "longitude": city.longitude + self.rng.uniform(-0.05, 0.05),
            "device": self.rng.choice(list(DeviceType)),
            "device_fingerprint": device,
            "ip_address": self.fake.ipv4_public(),
            "timestamp": now,
            "is_fraud": inject_fraud,
        }

        if inject_fraud:
            base = self.fraud_injector.apply(profile, base)
            base["is_fraud"] = True

        tx = Transaction(**base)

        # Update user profile state
        profile.last_transaction_time = now
        profile.last_latitude = float(base["latitude"])
        profile.last_longitude = float(base["longitude"])
        profile.transaction_count += 1
        profile.recent_window.append(now.timestamp())

        return tx


# ── Kafka Producer ─────────────────────────────────────────────────────────────
def make_kafka_producer(bootstrap_servers: str) -> Producer:
    conf = {
        "bootstrap.servers": bootstrap_servers,
        "acks": "all",
        "retries": 5,
        "retry.backoff.ms": 500,
        "compression.type": "lz4",
        "batch.num.messages": 1000,
        "queue.buffering.max.ms": 100,
        "queue.buffering.max.messages": 100000,
        "message.max.bytes": 1048576,
    }
    return Producer(conf)


def delivery_callback(err, msg) -> None:
    if err:
        log.error("Kafka delivery failed", error=str(err))
        KAFKA_PUBLISH_ERRORS.inc()


# ── Main Generator Loop ────────────────────────────────────────────────────────
class TransactionGenerator:
    def __init__(self, config, producer: Optional[Producer] = None) -> None:
        self.cfg = config
        self.fake = Faker(seed=config.seed)
        self.rng = random.Random(config.seed)
        self.fraud_injector = FraudPatternInjector(self.rng, self.fake)
        self.user_store = UserProfileStore(config.num_users, config.seed, self.fake)
        self.factory = TransactionFactory(self.rng, self.fake, self.fraud_injector)
        self.producer = producer or (
            make_kafka_producer(config.kafka_bootstrap_servers)
            if config.output_mode == "kafka"
            else None
        )
        self._stop_event = threading.Event()
        self._total_sent = 0
        self._tps_window: deque = deque(maxlen=100)

    def _publish(self, tx: Transaction) -> None:
        payload = json.dumps(tx.to_kafka_payload()).encode("utf-8")

        if self.cfg.output_mode == "kafka" and self.producer:
            self.producer.produce(
                topic=self.cfg.kafka_topic_raw,
                key=tx.user_id.encode(),
                value=payload,
                callback=delivery_callback,
            )
            self.producer.poll(0)  # Non-blocking poll for delivery reports

        elif self.cfg.output_mode == "stdout":
            print(payload.decode())

        elif self.cfg.output_mode == "file":
            with open(self.cfg.output_file, "a") as f:
                f.write(payload.decode() + "\n")

    def _report_tps(self) -> None:
        """Calculate and report actual TPS every second."""
        now = time.monotonic()
        self._tps_window.append(now)
        if len(self._tps_window) >= 2:
            elapsed = self._tps_window[-1] - self._tps_window[0]
            actual_tps = (len(self._tps_window) - 1) / elapsed if elapsed > 0 else 0
            CURRENT_TPS.set(actual_tps)

    def run(self) -> None:
        rate_limiter = TokenBucket(rate=float(self.cfg.tps))
        start_time = time.monotonic()
        deadline = start_time + self.cfg.duration if self.cfg.duration > 0 else float("inf")

        log.info(
            "Transaction generator started",
            tps=self.cfg.tps,
            fraud_rate=self.cfg.fraud_rate,
            num_users=self.cfg.num_users,
            output_mode=self.cfg.output_mode,
            duration=self.cfg.duration or "infinite",
        )

        def handle_signal(sig, frame):
            log.info("Shutdown signal received", signal=sig)
            self._stop_event.set()

        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)

        try:
            while not self._stop_event.is_set() and time.monotonic() < deadline:
                rate_limiter.wait_for_token()

                profile = self.user_store.get_random_user()
                inject_fraud = self.rng.random() < self.cfg.fraud_rate

                with PUBLISH_LATENCY.time():
                    tx = self.factory.build(profile, inject_fraud=inject_fraud)
                    self._publish(tx)

                self._total_sent += 1
                label = "fraud" if inject_fraud else "legitimate"
                TRANSACTIONS_PRODUCED.labels(fraud_label=label).inc()
                self._report_tps()

                if self._total_sent % 1000 == 0:
                    log.info(
                        "Progress",
                        total_sent=self._total_sent,
                        fraud_injected=round(self.cfg.fraud_rate * 100, 1),
                    )
        finally:
            if self.producer:
                log.info("Flushing Kafka producer queue...")
                self.producer.flush(timeout=30)
            log.info("Generator stopped", total_sent=self._total_sent)


# ── CLI Interface ──────────────────────────────────────────────────────────────
@click.command()
@click.option("--tps", default=None, type=int, help="Transactions per second")
@click.option("--fraud-rate", default=None, type=float, help="Fraud injection rate (0.0-1.0)")
@click.option("--duration", default=0, type=int, help="Run for N seconds (0=infinite)")
@click.option("--mode", "output_mode", default=None, type=click.Choice(["kafka", "stdout", "file"]))
@click.option("--num-users", default=None, type=int)
@click.option("--metrics-port", default=None, type=int, help="Prometheus metrics port")
def main(tps, fraud_rate, duration, output_mode, num_users, metrics_port):
    """
    Real-Time Fraud Detection Pipeline — Transaction Generator

    Produces synthetic credit card transactions to Kafka with
    configurable fraud injection patterns.

    \b
    Examples:
      python -m data_generator.producer --tps 20
      python -m data_generator.producer --tps 200 --fraud-rate 0.5 --duration 60
      python -m data_generator.producer --mode stdout --tps 5
    """
    cfg = get_config()

    # CLI overrides (higher priority than env)
    if tps is not None:
        cfg.tps = tps
    if fraud_rate is not None:
        cfg.fraud_rate = fraud_rate
    if duration:
        cfg.duration = duration
    if output_mode:
        cfg.output_mode = output_mode
    if num_users:
        cfg.num_users = num_users

    port = metrics_port or cfg.metrics_port
    start_http_server(port)
    log.info("Prometheus metrics server started", port=port)

    generator = TransactionGenerator(cfg)
    generator.run()


if __name__ == "__main__":
    main()

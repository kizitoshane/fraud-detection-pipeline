"""
spark_streaming/postgres_sink.py
──────────────────────────────────
Writes scored transactions and fraud alerts to PostgreSQL via SQLAlchemy.
Called from Spark's foreachBatch — each call receives a micro-batch as a
pandas DataFrame, enabling efficient bulk upserts.

Design decisions:
  - Uses INSERT ... ON CONFLICT DO NOTHING for idempotency
  - Batches are committed atomically
  - Connection pool shared across micro-batch calls
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

_engine = None
_SessionFactory = None


def _get_engine():
    global _engine, _SessionFactory
    if _engine is None:
        url = os.getenv(
            "DATABASE_URL",
            "postgresql+psycopg2://fraud_user:fraud_secure_pass_2024@localhost:5432/fraud_detection",
        )
        _engine = create_engine(
            url,
            pool_size=10,
            max_overflow=20,
            pool_pre_ping=True,
            pool_recycle=3600,
        )
        _SessionFactory = sessionmaker(bind=_engine)
    return _engine


@contextmanager
def get_session():
    SessionFactory = _SessionFactory or sessionmaker(bind=_get_engine())
    session = SessionFactory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def write_transactions_batch(rows: list[dict]) -> int:
    """
    Upsert a batch of raw transactions.
    ON CONFLICT DO NOTHING ensures idempotency on Spark retries.
    """
    if not rows:
        return 0

    sql = text("""
        INSERT INTO transactions (
            transaction_id, user_id, amount, merchant, merchant_category,
            location, latitude, longitude, device, device_fingerprint,
            ip_address, timestamp, ingested_at
        ) VALUES (
            :transaction_id, :user_id, :amount, :merchant, :merchant_category,
            :location, :latitude, :longitude, :device, :device_fingerprint,
            :ip_address, :timestamp, NOW()
        )
        ON CONFLICT (transaction_id) DO NOTHING
    """)

    with get_session() as session:
        session.execute(sql, rows)

    return len(rows)


def write_predictions_batch(rows: list[dict]) -> int:
    """
    Insert fraud prediction records (one per scored transaction).
    """
    if not rows:
        return 0

    sql = text("""
        INSERT INTO fraud_predictions (
            transaction_id, fraud_probability, model_version,
            risk_level, features, predicted_at
        ) VALUES (
            :transaction_id, :fraud_probability, :model_version,
            :risk_level, :features::jsonb, NOW()
        )
        ON CONFLICT DO NOTHING
    """)

    with get_session() as session:
        session.execute(sql, rows)

    return len(rows)


def write_alerts_batch(rows: list[dict]) -> int:
    """Insert fraud alert records."""
    if not rows:
        return 0

    sql = text("""
        INSERT INTO fraud_alerts (
            transaction_id, fraud_score, risk_level, notified_channels, created_at
        ) VALUES (
            :transaction_id, :fraud_score, :risk_level,
            :notified_channels::text[], NOW()
        )
        ON CONFLICT DO NOTHING
    """)

    with get_session() as session:
        session.execute(sql, rows)

    return len(rows)

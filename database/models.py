"""
database/models.py
───────────────────
SQLAlchemy ORM models — single source of truth for table structure.
Matches schema.sql exactly (schema.sql is authoritative for Alembic migrations).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Numeric,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


class Transaction(Base):
    __tablename__ = "transactions"

    transaction_id = Column(String, primary_key=True)
    user_id = Column(String, nullable=False, index=True)
    amount = Column(Numeric(12, 2), nullable=False)
    merchant = Column(String)
    merchant_category = Column(String)
    location = Column(String)
    latitude = Column(Float)
    longitude = Column(Float)
    device = Column(String)
    device_fingerprint = Column(String)
    ip_address = Column(String)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    ingested_at = Column(DateTime(timezone=True), server_default=func.now())

    predictions = relationship("FraudPrediction", back_populates="transaction")
    alerts = relationship("FraudAlert", back_populates="transaction")

    def __repr__(self) -> str:
        return f"<Transaction {self.transaction_id} user={self.user_id} amount={self.amount}>"


class FraudPrediction(Base):
    __tablename__ = "fraud_predictions"

    prediction_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    transaction_id = Column(String, ForeignKey("transactions.transaction_id"), nullable=False)
    fraud_probability = Column(Numeric(6, 5), nullable=False)
    model_version = Column(String, nullable=False)
    risk_level = Column(String, nullable=False)
    features = Column(JSONB)
    predicted_at = Column(DateTime(timezone=True), server_default=func.now(), index=True)

    transaction = relationship("Transaction", back_populates="predictions")

    __table_args__ = (
        Index("idx_predictions_high_risk", "risk_level",
              postgresql_where=risk_level.in_(["HIGH", "CRITICAL"])),
    )


class FraudAlert(Base):
    __tablename__ = "fraud_alerts"

    alert_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    transaction_id = Column(String, ForeignKey("transactions.transaction_id"), nullable=False)
    fraud_score = Column(Numeric(6, 5), nullable=False)
    risk_level = Column(String, nullable=False)
    notified_channels = Column(ARRAY(String), default=[])
    created_at = Column(DateTime(timezone=True), server_default=func.now(), index=True)
    resolved_at = Column(DateTime(timezone=True))
    is_false_positive = Column(Boolean, default=False, nullable=False)
    analyst_notes = Column(Text)

    transaction = relationship("Transaction", back_populates="alerts")


class ModelRegistryMetadata(Base):
    __tablename__ = "model_registry_metadata"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_name = Column(String, nullable=False)
    model_version = Column(String, nullable=False)
    stage = Column(String, nullable=False)
    auc_roc = Column(Numeric(6, 5))
    auc_pr = Column(Numeric(6, 5))
    precision_score = Column(Numeric(6, 5))
    recall_score = Column(Numeric(6, 5))
    f1_score = Column(Numeric(6, 5))
    registered_at = Column(DateTime(timezone=True), server_default=func.now())

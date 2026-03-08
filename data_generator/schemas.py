"""
data_generator/schemas.py
─────────────────────────
Pydantic v2 schemas for transaction events.
All events are validated at the boundary (before Kafka publish) to
catch bad data early — the same principle used in production fintech systems.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class DeviceType(str, Enum):
    MOBILE = "mobile"
    DESKTOP = "desktop"
    TABLET = "tablet"
    POS_TERMINAL = "pos_terminal"
    ATM = "atm"


class MerchantCategory(str, Enum):
    ELECTRONICS = "electronics"
    GROCERIES = "groceries"
    RESTAURANTS = "restaurants"
    TRAVEL = "travel"
    GAS_STATION = "gas_station"
    ONLINE_RETAIL = "online_retail"
    ATM_WITHDRAWAL = "atm_withdrawal"
    LUXURY_GOODS = "luxury_goods"
    HEALTHCARE = "healthcare"
    ENTERTAINMENT = "entertainment"
    UTILITIES = "utilities"
    UNKNOWN = "unknown"


# Higher risk score = higher baseline fraud risk for this category
MERCHANT_RISK_SCORES: dict[str, float] = {
    MerchantCategory.ELECTRONICS: 0.35,
    MerchantCategory.ATM_WITHDRAWAL: 0.45,
    MerchantCategory.LUXURY_GOODS: 0.40,
    MerchantCategory.ONLINE_RETAIL: 0.30,
    MerchantCategory.TRAVEL: 0.25,
    MerchantCategory.GAS_STATION: 0.20,
    MerchantCategory.GROCERIES: 0.05,
    MerchantCategory.RESTAURANTS: 0.08,
    MerchantCategory.HEALTHCARE: 0.10,
    MerchantCategory.ENTERTAINMENT: 0.12,
    MerchantCategory.UTILITIES: 0.05,
    MerchantCategory.UNKNOWN: 0.50,
}


class Transaction(BaseModel):
    """
    Immutable transaction event — the canonical unit of the pipeline.

    Matches the schema enforced in the Kafka Schema Registry and
    the `transactions` PostgreSQL table.
    """

    transaction_id: str = Field(
        default_factory=lambda: f"TX{uuid.uuid4().hex[:12].upper()}",
        description="Globally unique transaction identifier",
    )
    user_id: str = Field(..., description="User identifier (hashed in prod)")
    amount: Decimal = Field(..., gt=Decimal("0"), le=Decimal("100000"), description="Transaction amount USD")
    merchant: str = Field(..., min_length=1, max_length=128)
    merchant_category: MerchantCategory = Field(default=MerchantCategory.UNKNOWN)
    location: str = Field(..., description="City, Country")
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    device: DeviceType = Field(default=DeviceType.MOBILE)
    device_fingerprint: str = Field(..., description="Hashed device identifier")
    ip_address: str = Field(..., description="IPv4 or IPv6 address")
    timestamp: datetime = Field(..., description="Event time (UTC)")
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")

    # Injected by generator only — stripped before Kafka publish in production
    is_fraud: bool = Field(default=False, exclude=False)

    @field_validator("amount", mode="before")
    @classmethod
    def round_amount(cls, v: object) -> Decimal:
        return round(Decimal(str(v)), 2)

    @field_validator("ip_address", mode="before")
    @classmethod
    def validate_ip(cls, v: str) -> str:
        import ipaddress
        ipaddress.ip_address(v)
        return v

    @model_validator(mode="after")
    def validate_timestamp_not_future(self) -> "Transaction":
        from datetime import timezone
        now = datetime.now(tz=timezone.utc)
        ts = self.timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        # Allow up to 5 minutes in the future (clock skew)
        if (ts - now).total_seconds() > 300:
            raise ValueError(f"Timestamp {ts} is too far in the future.")
        return self

    @property
    def merchant_risk_score(self) -> float:
        return MERCHANT_RISK_SCORES.get(self.merchant_category, 0.5)

    def to_kafka_payload(self) -> dict:
        """Serialize to dict for Kafka JSON encoding."""
        data = self.model_dump(mode="json")
        data["amount"] = float(self.amount)
        data["timestamp"] = self.timestamp.isoformat()
        return data


class ScoredTransaction(BaseModel):
    """Transaction enriched with fraud prediction."""

    transaction_id: str
    user_id: str
    amount: float
    merchant_category: str
    location: str
    timestamp: datetime
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    risk_level: str  # LOW | MEDIUM | HIGH | CRITICAL
    model_version: str
    features: dict
    scored_at: datetime


class FraudAlert(BaseModel):
    """Alert dispatched when fraud_probability exceeds threshold."""

    alert_id: str = Field(default_factory=lambda: f"ALT{uuid.uuid4().hex[:10].upper()}")
    transaction_id: str
    user_id: str
    fraud_score: float
    risk_level: str
    merchant: str
    amount: float
    location: str
    created_at: datetime
    notified_channels: list[str] = Field(default_factory=list)

    @property
    def is_critical(self) -> bool:
        return self.fraud_score >= 0.97

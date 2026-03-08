"""
tests/conftest.py
──────────────────
Shared pytest fixtures for unit and integration tests.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def sample_transaction() -> dict:
    return {
        "transaction_id": "TX_TEST_001",
        "user_id": "U_TEST_001",
        "amount": 250.00,
        "merchant": "Test Electronics Store",
        "merchant_category": "electronics",
        "location": "New York, US",
        "latitude": 40.7128,
        "longitude": -74.0060,
        "device": "mobile",
        "device_fingerprint": "DEV-AABBCCDD",
        "ip_address": "192.168.1.100",
        "timestamp": datetime(2025, 6, 15, 14, 30, tzinfo=timezone.utc).isoformat(),
        "currency": "USD",
        "is_fraud": False,
    }


@pytest.fixture
def fraud_transaction() -> dict:
    return {
        "transaction_id": "TX_FRAUD_001",
        "user_id": "U_TEST_002",
        "amount": 9200.00,    # Near hard-block threshold
        "merchant": "Sketchy Luxury LLC",
        "merchant_category": "luxury_goods",
        "location": "Lagos, NG",
        "latitude": 6.5244,
        "longitude": 3.3792,
        "device": "mobile",
        "device_fingerprint": "DEV-UNKNOWN-XXXX",
        "ip_address": "10.0.0.1",
        "timestamp": datetime(2025, 6, 15, 2, 15, tzinfo=timezone.utc).isoformat(),  # 2am
        "currency": "USD",
        "is_fraud": True,
    }


@pytest.fixture
def user_profile_empty() -> dict:
    return {}


@pytest.fixture
def user_profile_established() -> dict:
    return {
        "avg_amount": 120.0,
        "velocity_10min": 1,
        "known_devices": ["DEV-AABBCCDD", "DEV-EEFF0011"],
        "home_latitude": 40.7128,
        "home_longitude": -74.0060,
        "last_latitude": 40.7128,
        "last_longitude": -74.0060,
        "last_transaction_timestamp": datetime(2025, 6, 15, 14, 0, tzinfo=timezone.utc).timestamp(),
        "recent_categories": ["groceries", "restaurants"],
    }


@pytest.fixture
def impossible_travel_profile() -> dict:
    """Profile with last transaction in London."""
    return {
        "avg_amount": 100.0,
        "velocity_10min": 1,
        "known_devices": [],
        "home_latitude": 51.5074,
        "home_longitude": -0.1278,
        "last_latitude": 51.5074,   # London
        "last_longitude": -0.1278,
        "last_transaction_timestamp": datetime(2025, 6, 15, 14, 25, tzinfo=timezone.utc).timestamp(),
        "recent_categories": [],
    }

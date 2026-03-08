"""
tests/unit/test_schemas.py
───────────────────────────
Unit tests for Pydantic v2 transaction schemas.
"""

import pytest
from pydantic import ValidationError
from datetime import datetime, timezone

from data_generator.schemas import Transaction, FraudAlert, MerchantCategory


class TestTransactionSchema:
    def test_valid_transaction(self, sample_transaction):
        tx = Transaction(**sample_transaction)
        assert tx.transaction_id == "TX_TEST_001"
        assert tx.amount == pytest.approx(250.0)

    def test_invalid_amount_negative(self, sample_transaction):
        with pytest.raises(ValidationError):
            Transaction(**{**sample_transaction, "amount": -100.0})

    def test_invalid_amount_zero(self, sample_transaction):
        with pytest.raises(ValidationError):
            Transaction(**{**sample_transaction, "amount": 0.0})

    def test_invalid_amount_too_large(self, sample_transaction):
        with pytest.raises(ValidationError):
            Transaction(**{**sample_transaction, "amount": 200000.0})

    def test_invalid_latitude(self, sample_transaction):
        with pytest.raises(ValidationError):
            Transaction(**{**sample_transaction, "latitude": 91.0})

    def test_invalid_longitude(self, sample_transaction):
        with pytest.raises(ValidationError):
            Transaction(**{**sample_transaction, "longitude": 200.0})

    def test_invalid_ip_address(self, sample_transaction):
        with pytest.raises(ValidationError):
            Transaction(**{**sample_transaction, "ip_address": "not-an-ip"})

    def test_invalid_currency_code(self, sample_transaction):
        with pytest.raises(ValidationError):
            Transaction(**{**sample_transaction, "currency": "DOLLAR"})

    def test_amount_rounds_to_2dp(self, sample_transaction):
        tx = Transaction(**{**sample_transaction, "amount": 99.999})
        assert tx.amount == pytest.approx(100.0)

    def test_auto_generated_transaction_id(self, sample_transaction):
        data = {**sample_transaction}
        data.pop("transaction_id")
        tx = Transaction(**data)
        assert tx.transaction_id.startswith("TX")

    def test_to_kafka_payload_serializable(self, sample_transaction):
        import json
        tx = Transaction(**sample_transaction)
        payload = tx.to_kafka_payload()
        # Should be JSON-serializable
        json_str = json.dumps(payload)
        assert "transaction_id" in json_str
        assert isinstance(payload["amount"], float)

    def test_merchant_risk_score_property(self, sample_transaction):
        tx = Transaction(**{**sample_transaction, "merchant_category": MerchantCategory.ELECTRONICS})
        assert tx.merchant_risk_score == pytest.approx(0.35)

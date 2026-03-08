"""
tests/unit/test_fraud_rules.py
───────────────────────────────
Unit tests for the deterministic rule-based fraud engine.
Fast, isolated — no external dependencies required.
"""

import pytest
from models.fraud_rules import FraudRuleEngine, RuleResult


@pytest.fixture
def engine() -> FraudRuleEngine:
    return FraudRuleEngine()


class TestFraudRuleEngine:

    def test_legitimate_transaction_scores_low(self, engine, sample_transaction, user_profile_established):
        result = engine.evaluate(sample_transaction, user_profile_established)
        assert result.total_score < 0.75, f"Expected LOW score, got {result.total_score}"
        assert result.risk_level == "LOW"
        assert not result.is_fraud

    def test_hard_block_near_limit_amount(self, engine, sample_transaction):
        tx = {**sample_transaction, "amount": 9600.0}
        result = engine.evaluate(tx, {})
        assert result.total_score == 1.0
        assert "R01_HARD_BLOCK_AMOUNT" in result.triggered_rules
        assert result.is_fraud
        assert result.risk_level == "CRITICAL"

    def test_high_amount_rule_triggers(self, engine, sample_transaction):
        tx = {**sample_transaction, "amount": 1500.0}
        result = engine.evaluate(tx, {})
        assert result.rule_scores.get("high_amount", 0) >= 0.40
        assert "R02_HIGH_AMOUNT" in result.triggered_rules

    def test_medium_amount_rule_triggers(self, engine, sample_transaction):
        tx = {**sample_transaction, "amount": 600.0}
        result = engine.evaluate(tx, {})
        assert result.rule_scores.get("high_amount", 0) == 0.15
        assert "R02_MEDIUM_AMOUNT" in result.triggered_rules

    def test_high_velocity_rule(self, engine, sample_transaction):
        profile = {"velocity_10min": 12, "avg_amount": 100.0}
        result = engine.evaluate(sample_transaction, profile)
        assert "R04_HIGH_VELOCITY" in result.triggered_rules
        assert result.rule_scores.get("velocity", 0) == 0.35

    def test_medium_velocity_rule(self, engine, sample_transaction):
        profile = {"velocity_10min": 6, "avg_amount": 100.0}
        result = engine.evaluate(sample_transaction, profile)
        assert "R04_MEDIUM_VELOCITY" in result.triggered_rules
        assert result.rule_scores.get("velocity", 0) == 0.20

    def test_new_device_rule(self, engine, sample_transaction):
        profile = {"known_devices": ["DEV-OLD-001", "DEV-OLD-002"]}
        tx = {**sample_transaction, "device_fingerprint": "DEV-BRAND-NEW"}
        result = engine.evaluate(tx, profile)
        assert "R05_NEW_DEVICE" in result.triggered_rules
        assert result.rule_scores.get("new_device", 0) == 0.20

    def test_known_device_no_flag(self, engine, sample_transaction):
        profile = {"known_devices": ["DEV-AABBCCDD"]}
        result = engine.evaluate(sample_transaction, profile)
        assert "R05_NEW_DEVICE" not in result.triggered_rules

    def test_impossible_travel_rule(self, engine, impossible_travel_profile):
        """London to Tokyo 5 minutes later — should trigger impossible travel."""
        from datetime import datetime, timezone
        tokyo_tx = {
            "transaction_id": "TX_TOKYO",
            "user_id": "U_TEST",
            "amount": 100.0,
            "merchant": "Tokyo Shop",
            "merchant_category": "electronics",
            "latitude": 35.6762,   # Tokyo
            "longitude": 139.6503,
            "device": "mobile",
            "device_fingerprint": "DEV-123",
            "ip_address": "1.2.3.4",
            "timestamp": datetime(2025, 6, 15, 14, 30, tzinfo=timezone.utc).isoformat(),  # 5 min after London
        }
        result = engine.evaluate(tokyo_tx, impossible_travel_profile)
        assert "R06_IMPOSSIBLE_TRAVEL" in result.triggered_rules
        assert result.rule_scores.get("impossible_travel", 0) == 0.50

    def test_high_risk_merchant_rule(self, engine, sample_transaction):
        tx = {**sample_transaction, "merchant_category": "atm_withdrawal"}
        result = engine.evaluate(tx, {})
        assert "R07_HIGH_RISK_MERCHANT" in result.triggered_rules

    def test_multiple_rules_additive_scoring(self, engine, sample_transaction):
        """Multiple rules should compound the fraud score."""
        tx = {**sample_transaction, "merchant_category": "luxury_goods"}
        profile = {
            "velocity_10min": 15,
            "avg_amount": 50.0,
        }
        tx["amount"] = 1200.0  # Triggers R02 and potentially R03
        result = engine.evaluate(tx, profile)
        # Should have at least high_amount + velocity + high_risk_merchant
        assert len(result.triggered_rules) >= 3
        assert result.total_score >= 0.75
        assert result.is_fraud

    def test_score_is_clamped_at_one(self, engine, sample_transaction):
        """Score should never exceed 1.0 even with many triggering rules."""
        tx = {**sample_transaction, "amount": 2000.0, "merchant_category": "luxury_goods"}
        profile = {
            "velocity_10min": 20,
            "avg_amount": 10.0,
            "known_devices": ["SOME-OTHER-DEVICE"],
        }
        result = engine.evaluate(tx, profile)
        assert result.total_score <= 1.0

    def test_empty_profile_safe(self, engine, sample_transaction):
        """Engine should not crash with empty user profile."""
        result = engine.evaluate(sample_transaction, {})
        assert isinstance(result.total_score, float)

    def test_result_risk_levels(self, engine):
        """Verify risk level thresholds."""
        def make_result(score):
            r = RuleResult("TX_TEST", "U_TEST")
            r.rule_scores["test"] = score
            return r

        assert make_result(0.10).risk_level == "LOW"
        assert make_result(0.75).risk_level == "MEDIUM"
        assert make_result(0.90).risk_level == "HIGH"
        assert make_result(0.97).risk_level == "CRITICAL"

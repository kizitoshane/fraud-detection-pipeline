"""
models/fraud_rules.py
──────────────────────
Deterministic rule-based fraud scoring engine.

Serves as:
  1. A fast fallback when the ML model is not yet loaded/trained
  2. A hard-override for high-confidence cases that bypass the model
  3. A baseline for comparing ML improvements during evaluation

Rules are prioritized and scored additively.
Final score is clamped to [0.0, 1.0].

This follows the "defense in depth" principle used at Stripe and PayPal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from data_generator.geolocation import is_impossible_travel


# ── Configuration ─────────────────────────────────────────────────────────────
HARD_BLOCK_AMOUNT = 9500.0         # Always flag (near card limit scraping)
HIGH_AMOUNT_THRESHOLD = 1000.0     # Large transaction
MEDIUM_AMOUNT_THRESHOLD = 500.0
VELOCITY_HIGH = 10                 # Transactions in 10-min window
VELOCITY_MEDIUM = 5
AMOUNT_DEVIATION_MULTIPLIER = 5.0  # 5x user average = suspicious


@dataclass
class RuleResult:
    """Result of applying the rule engine to a transaction."""

    transaction_id: str
    user_id: str
    rule_scores: dict[str, float] = field(default_factory=dict)
    triggered_rules: list[str] = field(default_factory=list)

    @property
    def total_score(self) -> float:
        return min(1.0, sum(self.rule_scores.values()))

    @property
    def risk_level(self) -> str:
        s = self.total_score
        if s >= 0.97:
            return "CRITICAL"
        elif s >= 0.90:
            return "HIGH"
        elif s >= 0.75:
            return "MEDIUM"
        return "LOW"

    @property
    def is_fraud(self) -> bool:
        return self.total_score >= 0.75


class FraudRuleEngine:
    """
    Evaluates deterministic fraud rules and returns a composite score.
    Rules are designed to be independently interpretable — critical for
    regulatory compliance and fraud analyst review.
    """

    def evaluate(self, transaction: dict, user_profile: dict | None = None) -> RuleResult:
        """
        Apply all rules to a transaction and return scored result.

        Args:
            transaction: raw transaction dict (matches Transaction schema)
            user_profile: user historical context from Redis/DB

        Returns: RuleResult with per-rule scores and total
        """
        result = RuleResult(
            transaction_id=transaction.get("transaction_id", "UNKNOWN"),
            user_id=transaction.get("user_id", "UNKNOWN"),
        )
        profile = user_profile or {}

        amount = float(transaction.get("amount", 0))
        velocity = int(profile.get("velocity_10min", 1))
        user_avg = float(profile.get("avg_amount", amount))
        merchant_cat = transaction.get("merchant_category", "unknown")
        device_fp = transaction.get("device_fingerprint", "")
        known_devices = profile.get("known_devices", [])

        # ── Rule 1: Hard block (near-limit amount) ─────────────────────────
        if amount >= HARD_BLOCK_AMOUNT:
            result.rule_scores["hard_block_amount"] = 1.0
            result.triggered_rules.append("R01_HARD_BLOCK_AMOUNT")
            return result  # Short-circuit: immediate flag

        # ── Rule 2: High amount ────────────────────────────────────────────
        if amount >= HIGH_AMOUNT_THRESHOLD:
            result.rule_scores["high_amount"] = 0.40
            result.triggered_rules.append("R02_HIGH_AMOUNT")
        elif amount >= MEDIUM_AMOUNT_THRESHOLD:
            result.rule_scores["high_amount"] = 0.15
            result.triggered_rules.append("R02_MEDIUM_AMOUNT")

        # ── Rule 3: Amount deviation from user average ─────────────────────
        if user_avg > 0 and (amount / user_avg) >= AMOUNT_DEVIATION_MULTIPLIER:
            score = min(0.35, 0.05 * (amount / user_avg))
            result.rule_scores["amount_deviation"] = score
            result.triggered_rules.append("R03_AMOUNT_DEVIATION")

        # ── Rule 4: Transaction velocity ───────────────────────────────────
        if velocity >= VELOCITY_HIGH:
            result.rule_scores["velocity"] = 0.35
            result.triggered_rules.append("R04_HIGH_VELOCITY")
        elif velocity >= VELOCITY_MEDIUM:
            result.rule_scores["velocity"] = 0.20
            result.triggered_rules.append("R04_MEDIUM_VELOCITY")

        # ── Rule 5: New device fingerprint ─────────────────────────────────
        if device_fp and known_devices and device_fp not in known_devices:
            result.rule_scores["new_device"] = 0.20
            result.triggered_rules.append("R05_NEW_DEVICE")

        # ── Rule 6: Impossible travel ──────────────────────────────────────
        prev_lat = profile.get("last_latitude")
        prev_lon = profile.get("last_longitude")
        prev_ts = profile.get("last_transaction_timestamp")
        curr_lat = float(transaction.get("latitude", 0))
        curr_lon = float(transaction.get("longitude", 0))
        curr_ts = transaction.get("timestamp")

        if all(v is not None for v in [prev_lat, prev_lon, prev_ts, curr_ts]):
            import datetime
            if isinstance(curr_ts, str):
                curr_ts = datetime.datetime.fromisoformat(curr_ts)
            elapsed = curr_ts.timestamp() - float(prev_ts)
            if is_impossible_travel(float(prev_lat), float(prev_lon), curr_lat, curr_lon, elapsed):
                result.rule_scores["impossible_travel"] = 0.50
                result.triggered_rules.append("R06_IMPOSSIBLE_TRAVEL")

        # ── Rule 7: High-risk merchant category ────────────────────────────
        HIGH_RISK_CATS = {"atm_withdrawal", "luxury_goods", "unknown"}
        if merchant_cat in HIGH_RISK_CATS:
            result.rule_scores["high_risk_merchant"] = 0.15
            result.triggered_rules.append("R07_HIGH_RISK_MERCHANT")

        # ── Rule 8: Multiple different merchant categories in window ────────
        recent_categories = set(profile.get("recent_categories", []))
        if len(recent_categories) >= 5:
            result.rule_scores["category_diversity"] = 0.10
            result.triggered_rules.append("R08_HIGH_CATEGORY_DIVERSITY")

        return result


# Module-level singleton for import convenience
_engine: FraudRuleEngine | None = None


def get_rule_engine() -> FraudRuleEngine:
    global _engine
    if _engine is None:
        _engine = FraudRuleEngine()
    return _engine

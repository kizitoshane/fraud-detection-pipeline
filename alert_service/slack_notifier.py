"""
alert_service/slack_notifier.py
────────────────────────────────
Slack webhook notifier for fraud alerts.
Formats rich messages with risk-based color coding.
"""

from __future__ import annotations

import os

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from data_generator.schemas import FraudAlert

WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "")

RISK_COLORS = {
    "LOW": "#36a64f",
    "MEDIUM": "#FFA500",
    "HIGH": "#D00000",
    "CRITICAL": "#6600CC",
}
RISK_EMOJIS = {
    "LOW": ":large_green_circle:",
    "MEDIUM": ":large_yellow_circle:",
    "HIGH": ":red_circle:",
    "CRITICAL": ":rotating_light:",
}


class SlackNotifier:
    def __init__(self, webhook_url: str = "") -> None:
        self.webhook_url = webhook_url or WEBHOOK_URL

    def _build_payload(self, alert: FraudAlert) -> dict:
        emoji = RISK_EMOJIS.get(alert.risk_level, ":warning:")
        color = RISK_COLORS.get(alert.risk_level, "#888888")
        return {
            "text": f"{emoji} *FRAUD ALERT — {alert.risk_level}* | Score: `{alert.fraud_score:.4f}`",
            "attachments": [
                {
                    "color": color,
                    "fields": [
                        {"title": "Alert ID", "value": alert.alert_id, "short": True},
                        {"title": "Transaction ID", "value": alert.transaction_id, "short": True},
                        {"title": "Amount", "value": f"${alert.amount:,.2f}", "short": True},
                        {"title": "Location", "value": alert.location, "short": True},
                        {"title": "Merchant", "value": alert.merchant, "short": True},
                        {"title": "User ID", "value": alert.user_id, "short": True},
                        {"title": "Fraud Score", "value": f"{alert.fraud_score:.4f}", "short": True},
                        {"title": "Risk Level", "value": alert.risk_level, "short": True},
                    ],
                    "footer": "Fraud Detection Pipeline",
                    "ts": int(alert.created_at.timestamp()),
                }
            ],
        }

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    def send(self, alert: FraudAlert) -> None:
        if not self.webhook_url:
            return
        payload = self._build_payload(alert)
        resp = httpx.post(self.webhook_url, json=payload, timeout=10.0)
        resp.raise_for_status()

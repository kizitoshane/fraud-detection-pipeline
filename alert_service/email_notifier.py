"""
alert_service/email_notifier.py
────────────────────────────────
SMTP email notifier for HIGH and CRITICAL fraud alerts.
Sends HTML-formatted alert emails with risk-level styling.
"""

from __future__ import annotations

import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from tenacity import retry, stop_after_attempt, wait_exponential

from data_generator.schemas import FraudAlert

SMTP_HOST = os.getenv("ALERT_EMAIL_SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("ALERT_EMAIL_SMTP_PORT", "587"))
EMAIL_USER = os.getenv("ALERT_EMAIL_USER", "")
EMAIL_PASS = os.getenv("ALERT_EMAIL_PASSWORD", "")
RECIPIENTS = os.getenv("ALERT_EMAIL_RECIPIENTS", "").split(",")

HTML_TEMPLATE = """
<html><body style="font-family:Arial,sans-serif;background:#0a0a0a;color:#eee;padding:20px">
  <div style="max-width:600px;margin:auto;background:#1a1a2e;border-radius:12px;padding:30px;
              border-left:6px solid {border_color}">
    <h1 style="color:{header_color};margin-top:0">⚠ Fraud Alert — {risk_level}</h1>
    <table width="100%" cellpadding="8" cellspacing="0">
      <tr><td style="color:#aaa">Alert ID</td><td><b>{alert_id}</b></td></tr>
      <tr><td style="color:#aaa">Transaction ID</td><td><b>{transaction_id}</b></td></tr>
      <tr><td style="color:#aaa">Amount</td><td><b>${amount:,.2f}</b></td></tr>
      <tr><td style="color:#aaa">Fraud Score</td><td><b style="color:{header_color}">{fraud_score:.4f}</b></td></tr>
      <tr><td style="color:#aaa">Location</td><td>{location}</td></tr>
      <tr><td style="color:#aaa">Merchant</td><td>{merchant}</td></tr>
      <tr><td style="color:#aaa">User ID</td><td>{user_id}</td></tr>
      <tr><td style="color:#aaa">Time</td><td>{created_at}</td></tr>
    </table>
    <p style="color:#666;font-size:12px;margin-top:30px">
      Fraud Detection Pipeline — Automated Alert System
    </p>
  </div>
</body></html>
"""

COLORS = {
    "HIGH": {"border": "#D00000", "header": "#FF4444"},
    "CRITICAL": {"border": "#6600CC", "header": "#CC44FF"},
}


class EmailNotifier:
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
    def send(self, alert: FraudAlert) -> None:
        if not EMAIL_USER or not RECIPIENTS:
            return

        colors = COLORS.get(alert.risk_level, {"border": "#888888", "header": "#AAAAAA"})
        html = HTML_TEMPLATE.format(
            border_color=colors["border"],
            header_color=colors["header"],
            risk_level=alert.risk_level,
            alert_id=alert.alert_id,
            transaction_id=alert.transaction_id,
            amount=alert.amount,
            fraud_score=alert.fraud_score,
            location=alert.location,
            merchant=alert.merchant,
            user_id=alert.user_id,
            created_at=alert.created_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
        )

        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"[FRAUD ALERT — {alert.risk_level}] Transaction {alert.transaction_id}"
        msg["From"] = EMAIL_USER
        msg["To"] = ", ".join(RECIPIENTS)
        msg.attach(MIMEText(html, "html"))

        with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
            server.ehlo()
            server.starttls()
            server.login(EMAIL_USER, EMAIL_PASS)
            server.sendmail(EMAIL_USER, RECIPIENTS, msg.as_string())

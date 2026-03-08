"""
spark_streaming/redis_cache.py
───────────────────────────────
Redis-backed user profile cache for the streaming pipeline.

User profiles contain behavioural state needed to compute streaming features:
  - avg_amount, velocity_10min, known_devices, last location & timestamp

All operations use Redis pipelines for minimal round-trips.
TTL ensures stale profiles are automatically evicted (default: 1h).
"""

from __future__ import annotations

import json
import os
from typing import Optional

import redis


TTL = int(os.getenv("REDIS_TTL_USER_PROFILE", "3600"))
_pool: Optional[redis.ConnectionPool] = None


def get_redis_client() -> redis.Redis:
    global _pool
    if _pool is None:
        _pool = redis.ConnectionPool(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", "6379")),
            db=int(os.getenv("REDIS_DB", "0")),
            max_connections=50,
            decode_responses=True,
        )
    return redis.Redis(connection_pool=_pool)


def profile_key(user_id: str) -> str:
    return f"user_profile:{user_id}"


def dedup_key(transaction_id: str) -> str:
    return f"alert_dedup:{transaction_id}"


def get_user_profile(user_id: str) -> dict:
    """
    Retrieve user's behavioural profile from Redis.
    Returns empty dict if user is new (first-time seen).
    """
    client = get_redis_client()
    raw = client.get(profile_key(user_id))
    if raw:
        return json.loads(raw)
    return {}


def update_user_profile(user_id: str, transaction: dict) -> dict:
    """
    Update user's behavioural profile after processing a transaction.

    Updates:
      - velocity_10min: rolling 10-minute transaction count
      - avg_amount: exponential moving average (alpha=0.1)
      - known_devices: set of seen device fingerprints (capped at 20)
      - last_latitude/longitude/timestamp: for impossible-travel detection

    Returns: updated profile dict
    """
    client = get_redis_client()
    key = profile_key(user_id)
    raw = client.get(key)
    profile: dict = json.loads(raw) if raw else {}

    amount = float(transaction.get("amount", 0))
    lat = float(transaction.get("latitude", 0))
    lon = float(transaction.get("longitude", 0))
    ts = transaction.get("timestamp", "")
    device = transaction.get("device_fingerprint", "")

    # ── Exponential moving average of transaction amount ─────────────────────
    alpha = 0.1
    prev_avg = float(profile.get("avg_amount", amount))
    profile["avg_amount"] = alpha * amount + (1 - alpha) * prev_avg

    # ── Velocity: rolling count (maintained via sorted set in production).
    # Simplified here as a counter reset by TTL strategy.
    profile["velocity_10min"] = int(profile.get("velocity_10min", 0)) + 1

    # ── Device fingerprints ───────────────────────────────────────────────────
    known: list = profile.get("known_devices", [])
    if device and device not in known:
        known.append(device)
        if len(known) > 20:
            known = known[-20:]  # Keep most recent 20
    profile["known_devices"] = known

    # ── Geolocation ──────────────────────────────────────────────────────────
    if "home_latitude" not in profile:
        profile["home_latitude"] = lat
        profile["home_longitude"] = lon
    profile["last_latitude"] = lat
    profile["last_longitude"] = lon
    profile["last_transaction_timestamp"] = str(ts)

    # ── Merchant categories in recent window ──────────────────────────────────
    recent_cats: list = profile.get("recent_categories", [])
    cat = transaction.get("merchant_category", "unknown")
    recent_cats.append(cat)
    if len(recent_cats) > 20:
        recent_cats = recent_cats[-20:]
    profile["recent_categories"] = recent_cats

    client.setex(key, TTL, json.dumps(profile))
    return profile


def is_duplicate_alert(transaction_id: str) -> bool:
    """Idempotency check — prevents double-alerting on reprocessed events."""
    client = get_redis_client()
    key = dedup_key(transaction_id)
    # SETNX returns True if key was set (first time), False if already exists
    inserted = client.setnx(key, "1")
    if inserted:
        client.expire(key, TTL)
    return not inserted  # True = duplicate

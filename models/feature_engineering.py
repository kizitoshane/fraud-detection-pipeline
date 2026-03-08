"""
models/feature_engineering.py
──────────────────────────────
Reusable feature engineering pipeline.  The same transformations are applied
at training time (batch, sklearn) AND at inference time (Spark Structured
Streaming, online).  Keeping them in one place prevents train/serve skew —
one of the most dangerous failure modes in production ML systems.

Features:
  ┌──────────────────────────────┬──────────────────────────────────────┐
  │ Feature                      │ Description                          │
  ├──────────────────────────────┼──────────────────────────────────────┤
  │ amount_log                   │ log1p(amount) — normalises skew      │
  │ amount_vs_avg_ratio          │ current / user_avg (z-score style)   │
  │ velocity_10min               │ txn count in 10-min window per user  │
  │ hour_of_day                  │ 0-23 — captures night-time fraud     │
  │ day_of_week                  │ 0-6                                  │
  │ is_weekend                   │ 0/1                                  │
  │ merchant_risk_score          │ category-level risk (0-1)            │
  │ device_is_new                │ 1 if device_fingerprint unseen       │
  │ distance_from_home_km        │ Haversine from user home city        │
  │ impossible_travel_flag       │ 1 if implausible speed vs prev txn   │
  │ amount_bucket                │ ordinal: micro/small/med/large/jumbo │
  └──────────────────────────────┴──────────────────────────────────────┘
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from data_generator.geolocation import haversine_distance_km, is_impossible_travel
from data_generator.schemas import MERCHANT_RISK_SCORES


# Amount bucket boundaries (USD)
AMOUNT_BUCKETS = [0, 10, 50, 200, 500, 1000, float("inf")]
AMOUNT_BUCKET_LABELS = [0, 1, 2, 3, 4, 5]  # ordinal encoding


def log_amount(amount: float) -> float:
    return math.log1p(max(amount, 0.0))


def amount_bucket(amount: float) -> int:
    for i, threshold in enumerate(AMOUNT_BUCKETS[1:], start=0):
        if amount <= threshold:
            return i
    return len(AMOUNT_BUCKETS) - 2


def amount_vs_avg_ratio(amount: float, user_avg: float) -> float:
    """How many multiples of user's average is this transaction?"""
    if user_avg <= 0:
        return 1.0
    return amount / user_avg


def hour_sin_cos(hour: int) -> tuple[float, float]:
    """Cyclical encoding for hour-of-day."""
    return math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24)


class FraudFeaturePipeline(BaseEstimator, TransformerMixin):
    """
    sklearn-compatible transformer that converts raw transaction dicts
    into a feature matrix for the XGBoost classifier.

    Input: pd.DataFrame with columns matching Transaction schema
    Output: pd.DataFrame with computed feature columns
    """

    FEATURE_NAMES = [
        "amount_log",
        "amount_vs_avg_ratio",
        "velocity_10min",
        "hour_sin",
        "hour_cos",
        "day_of_week",
        "is_weekend",
        "merchant_risk_score",
        "device_is_new",
        "distance_from_home_km",
        "impossible_travel_flag",
        "amount_bucket",
    ]

    def fit(self, X: pd.DataFrame, y=None) -> "FraudFeaturePipeline":
        # Stateless transformer — no fitting required
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # ── Amount features ──────────────────────────────────────────────────
        df["amount_log"] = df["amount"].apply(log_amount)
        df["amount_bucket"] = df["amount"].apply(amount_bucket).astype(int)

        # Ratio to user historical average
        if "user_avg_amount" in df.columns:
            df["amount_vs_avg_ratio"] = df.apply(
                lambda r: amount_vs_avg_ratio(r["amount"], r.get("user_avg_amount", r["amount"])),
                axis=1,
            )
        else:
            df["amount_vs_avg_ratio"] = 1.0

        # ── Velocity ──────────────────────────────────────────────────────────
        if "velocity_10min" not in df.columns:
            df["velocity_10min"] = 1  # Default; computed by Spark in streaming

        # ── Temporal features ─────────────────────────────────────────────────
        if "timestamp" in df.columns:
            ts = pd.to_datetime(df["timestamp"], utc=True)
            hours = ts.dt.hour
            df["hour_sin"] = np.sin(2 * np.pi * hours / 24)
            df["hour_cos"] = np.cos(2 * np.pi * hours / 24)
            df["day_of_week"] = ts.dt.dayofweek
            df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        else:
            df["hour_sin"] = 0.0
            df["hour_cos"] = 1.0
            df["day_of_week"] = 0
            df["is_weekend"] = 0

        # ── Merchant risk ─────────────────────────────────────────────────────
        df["merchant_risk_score"] = df.get("merchant_category", pd.Series(["unknown"] * len(df))).map(
            lambda cat: MERCHANT_RISK_SCORES.get(cat, 0.5)
        )

        # ── Device features ───────────────────────────────────────────────────
        if "device_is_new" not in df.columns:
            df["device_is_new"] = 0  # Default; computed by Redis lookup in streaming

        # ── Geolocation features ──────────────────────────────────────────────
        if "home_latitude" in df.columns and "latitude" in df.columns:
            df["distance_from_home_km"] = df.apply(
                lambda r: haversine_distance_km(
                    r.get("home_latitude", r["latitude"]),
                    r.get("home_longitude", r["longitude"]),
                    r["latitude"],
                    r["longitude"],
                ),
                axis=1,
            )
        else:
            df["distance_from_home_km"] = 0.0

        if "impossible_travel_flag" not in df.columns:
            df["impossible_travel_flag"] = 0

        return df[self.FEATURE_NAMES]

    def get_feature_names_out(self, input_features=None) -> list[str]:
        return self.FEATURE_NAMES


def compute_online_features(
    transaction: dict,
    user_profile: dict,
) -> dict[str, float]:
    """
    Compute features for a single transaction in the streaming path.
    Called by Spark's foreachBatch after Redis user profile lookup.

    Args:
        transaction: raw transaction dict
        user_profile: user state from Redis (velocity, avg_amount, last_location, known_devices)

    Returns: feature dict ready for model.predict()
    """
    amount = float(transaction.get("amount", 0))
    user_avg = float(user_profile.get("avg_amount", amount))
    velocity = int(user_profile.get("velocity_10min", 1))

    import datetime
    ts_raw = transaction.get("timestamp")
    if isinstance(ts_raw, str):
        ts = datetime.datetime.fromisoformat(ts_raw)
    elif isinstance(ts_raw, datetime.datetime):
        ts = ts_raw
    else:
        ts = datetime.datetime.now(tz=datetime.timezone.utc)

    hour = ts.hour
    hour_sin = math.sin(2 * math.pi * hour / 24)
    hour_cos = math.cos(2 * math.pi * hour / 24)
    dow = ts.weekday()

    merchant_cat = transaction.get("merchant_category", "unknown")
    risk = MERCHANT_RISK_SCORES.get(merchant_cat, 0.5)

    known_devices: list = user_profile.get("known_devices", [])
    device_fp = transaction.get("device_fingerprint", "")
    device_is_new = int(device_fp not in known_devices)

    lat = float(transaction.get("latitude", 0))
    lon = float(transaction.get("longitude", 0))
    home_lat = float(user_profile.get("home_latitude", lat))
    home_lon = float(user_profile.get("home_longitude", lon))
    distance = haversine_distance_km(home_lat, home_lon, lat, lon)

    prev_lat = user_profile.get("last_latitude")
    prev_lon = user_profile.get("last_longitude")
    prev_ts = user_profile.get("last_transaction_timestamp")
    impossible = 0
    if prev_lat is not None and prev_lon is not None and prev_ts is not None:
        elapsed = (ts.timestamp() - float(prev_ts))
        impossible = int(is_impossible_travel(float(prev_lat), float(prev_lon), lat, lon, elapsed))

    return {
        "amount_log": log_amount(amount),
        "amount_vs_avg_ratio": amount_vs_avg_ratio(amount, user_avg),
        "velocity_10min": float(velocity),
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "day_of_week": float(dow),
        "is_weekend": float(dow >= 5),
        "merchant_risk_score": risk,
        "device_is_new": float(device_is_new),
        "distance_from_home_km": distance,
        "impossible_travel_flag": float(impossible),
        "amount_bucket": float(amount_bucket(amount)),
    }

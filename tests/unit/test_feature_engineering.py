"""
tests/unit/test_feature_engineering.py
────────────────────────────────────────
Unit tests for the feature engineering pipeline.
Verifies correctness of computed features in both batch and online paths.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from models.feature_engineering import (
    FraudFeaturePipeline,
    amount_bucket,
    amount_vs_avg_ratio,
    compute_online_features,
    log_amount,
)


class TestAmountHelpers:
    def test_log_amount_zero(self):
        assert log_amount(0) == 0.0

    def test_log_amount_positive(self):
        assert log_amount(100) == pytest.approx(math.log1p(100))

    def test_log_amount_negative_clamped(self):
        assert log_amount(-50) == 0.0  # log1p(0)

    def test_amount_bucket_micro(self):
        assert amount_bucket(5.0) == 0

    def test_amount_bucket_small(self):
        assert amount_bucket(30.0) == 1

    def test_amount_bucket_medium(self):
        assert amount_bucket(150.0) == 2

    def test_amount_bucket_large(self):
        assert amount_bucket(350.0) == 3

    def test_amount_bucket_jumbo(self):
        assert amount_bucket(750.0) == 4

    def test_amount_bucket_extreme(self):
        assert amount_bucket(9999.0) == 5

    def test_amount_vs_avg_zero_avg(self):
        assert amount_vs_avg_ratio(100.0, 0.0) == 1.0

    def test_amount_vs_avg_ratio_normal(self):
        assert amount_vs_avg_ratio(200.0, 100.0) == pytest.approx(2.0)

    def test_amount_vs_avg_ratio_below_avg(self):
        assert amount_vs_avg_ratio(50.0, 100.0) == pytest.approx(0.5)


class TestFraudFeaturePipeline:
    @pytest.fixture
    def pipeline(self):
        return FraudFeaturePipeline()

    @pytest.fixture
    def sample_df(self, sample_transaction):
        df = pd.DataFrame([sample_transaction])
        df["user_avg_amount"] = 120.0
        df["velocity_10min"] = 2
        df["device_is_new"] = 0
        df["home_latitude"] = 40.7128
        df["home_longitude"] = -74.0060
        return df

    def test_output_columns_match_feature_names(self, pipeline, sample_df):
        result = pipeline.fit_transform(sample_df)
        assert list(result.columns) == FraudFeaturePipeline.FEATURE_NAMES

    def test_amount_log_computed(self, pipeline, sample_df):
        result = pipeline.fit_transform(sample_df)
        expected = math.log1p(250.0)
        assert result["amount_log"].iloc[0] == pytest.approx(expected, rel=1e-4)

    def test_amount_vs_avg_ratio_computed(self, pipeline, sample_df):
        result = pipeline.fit_transform(sample_df)
        expected = 250.0 / 120.0
        assert result["amount_vs_avg_ratio"].iloc[0] == pytest.approx(expected, rel=1e-4)

    def test_weekend_flag(self, pipeline, sample_df):
        # 2025-06-15 is a Sunday (weekday=6)
        result = pipeline.fit_transform(sample_df)
        assert result["is_weekend"].iloc[0] == 1.0

    def test_merchant_risk_score_electronics(self, pipeline, sample_df):
        result = pipeline.fit_transform(sample_df)
        # electronics = 0.35
        assert result["merchant_risk_score"].iloc[0] == pytest.approx(0.35)

    def test_distance_from_home_zero_for_home_city(self, pipeline, sample_df):
        # If user is in their home city, distance should be ~0
        result = pipeline.fit_transform(sample_df)
        assert result["distance_from_home_km"].iloc[0] == pytest.approx(0.0, abs=1.0)

    def test_all_features_finite(self, pipeline, sample_df):
        result = pipeline.fit_transform(sample_df)
        assert result.isnull().sum().sum() == 0
        for col in result.columns:
            assert np.isfinite(result[col].values).all(), f"Non-finite values in {col}"

    def test_output_shape(self, pipeline, sample_df):
        result = pipeline.fit_transform(sample_df)
        assert result.shape == (1, len(FraudFeaturePipeline.FEATURE_NAMES))


class TestOnlineFeatures:
    def test_compute_returns_all_feature_keys(self, sample_transaction, user_profile_established):
        features = compute_online_features(sample_transaction, user_profile_established)
        for key in FraudFeaturePipeline.FEATURE_NAMES:
            assert key in features, f"Missing feature: {key}"

    def test_new_device_detected(self, sample_transaction):
        profile = {"known_devices": ["DIFFERENT-DEVICE"]}
        sample_transaction["device_fingerprint"] = "NEW-DEVICE-XYZ"
        features = compute_online_features(sample_transaction, profile)
        assert features["device_is_new"] == 1.0

    def test_known_device_not_flagged(self, sample_transaction, user_profile_established):
        features = compute_online_features(sample_transaction, user_profile_established)
        assert features["device_is_new"] == 0.0

    def test_all_feature_values_finite(self, sample_transaction, user_profile_established):
        features = compute_online_features(sample_transaction, user_profile_established)
        for k, v in features.items():
            assert math.isfinite(v), f"Feature '{k}' is not finite: {v}"

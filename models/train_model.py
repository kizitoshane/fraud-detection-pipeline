"""
models/train_model.py
──────────────────────
XGBoost fraud detection model training pipeline.

Architecture:
  ColumnTransformer → XGBClassifier (wrapped in sklearn Pipeline)

Dataset: Synthetically generated with realistic class imbalance (~10% fraud).

MLflow tracking:
  - Logs all hyperparameters, metrics, and the trained model artifact
  - Registers model in the MLflow Model Registry
  - Promotes to "Production" if AUC-ROC exceeds the current champion

Run with:
  python -m models.train_model
  make train
"""

from __future__ import annotations

import json
import os
import random
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from data_generator.geolocation import CITIES
from data_generator.schemas import MerchantCategory, MERCHANT_RISK_SCORES
from models.feature_engineering import FraudFeaturePipeline, compute_online_features

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "fraud-detection")
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "fraud-xgboost")
RANDOM_SEED = 42
N_SAMPLES = 50_000    # Synthetic training set size
FRAUD_RATE = 0.12     # 12% fraud prevalence


def generate_training_data(n_samples: int = N_SAMPLES, fraud_rate: float = FRAUD_RATE, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate a synthetic labeled dataset for model training.

    Feature distributions are calibrated to match real-world fraud patterns.
    The Kaggle Credit Card Fraud dataset shows similar statistical properties.
    """
    rng = np.random.default_rng(seed)
    rng_py = random.Random(seed)
    n_fraud = int(n_samples * fraud_rate)
    n_legit = n_samples - n_fraud

    def make_records(n: int, is_fraud: bool) -> list[dict]:
        records = []
        cats = list(MerchantCategory)
        cities = CITIES

        for _ in range(n):
            if is_fraud:
                # Fraud: high amounts, high velocity, new device, risky merchant
                amount = float(rng.lognormal(mean=6.5, sigma=1.2))
                velocity = int(rng.integers(5, 25))
                user_avg = float(rng.lognormal(4.2, 0.6))
                device_is_new = int(rng.random() < 0.65)
                merchant_cat = rng_py.choice(
                    ["atm_withdrawal", "luxury_goods", "unknown", "electronics", "online_retail"]
                )
                city = rng_py.choice(cities)
                distance_from_home = float(rng.uniform(500, 15000))
                impossible_travel = int(rng.random() < 0.40)
                hour = int(rng.choice([0, 1, 2, 3, 22, 23]))  # Night bias
                dow = int(rng.integers(0, 7))
            else:
                # Legitimate: moderate amounts, low velocity
                amount = float(rng.lognormal(mean=4.2, sigma=0.8))
                velocity = int(rng.integers(1, 4))
                user_avg = float(rng.lognormal(4.5, 0.7))
                device_is_new = int(rng.random() < 0.05)
                merchant_cat = rng_py.choice(
                    ["groceries", "restaurants", "healthcare", "utilities", "gas_station"]
                )
                city = rng_py.choice(cities)
                distance_from_home = float(rng.uniform(0, 200))
                impossible_travel = 0
                hour = int(rng.integers(7, 22))  # Day bias
                dow = int(rng.integers(0, 7))

            records.append({
                "amount": max(0.01, amount),
                "user_avg_amount": max(0.01, user_avg),
                "velocity_10min": velocity,
                "merchant_category": merchant_cat,
                "device_is_new": device_is_new,
                "home_latitude": float(city.latitude),
                "home_longitude": float(city.longitude),
                "latitude": float(city.latitude) + float(rng.uniform(-5, 5)),
                "longitude": float(city.longitude) + float(rng.uniform(-5, 5)),
                "distance_from_home_km": distance_from_home,
                "impossible_travel_flag": impossible_travel,
                "hour": hour,
                "day_of_week": dow,
                "timestamp": datetime(2025, 1, 1, hour, 0, 0, tzinfo=timezone.utc),
                "is_fraud": int(is_fraud),
            })
        return records

    fraud_records = make_records(n_fraud, is_fraud=True)
    legit_records = make_records(n_legit, is_fraud=False)
    df = pd.DataFrame(fraud_records + legit_records)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    return df


def build_model_pipeline() -> Pipeline:
    """
    Constructs the sklearn Pipeline:
      FraudFeaturePipeline → StandardScaler → XGBClassifier
    """
    feature_pipe = FraudFeaturePipeline()

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=7,   # Accounts for class imbalance (88% legit : 12% fraud)
        use_label_encoder=False,
        eval_metric="aucpr",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        tree_method="hist",
    )

    pipeline = Pipeline([
        ("features", feature_pipe),
        ("scaler", StandardScaler()),
        ("classifier", xgb),
    ])

    return pipeline


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "auc_roc": roc_auc_score(y_test, y_prob),
        "auc_pr": average_precision_score(y_test, y_prob),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
    }

    # Confusion matrix breakdown
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    metrics.update({"true_positives": int(tp), "false_positives": int(fp), "false_negatives": int(fn), "true_negatives": int(tn)})

    print("\n" + "═" * 60)
    print("  MODEL EVALUATION REPORT")
    print("═" * 60)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<30} {v:.4f}")
        else:
            print(f"  {k:<30} {v}")
    print("═" * 60)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))

    return metrics


def get_current_production_auc() -> float:
    """Retrieve the AUC-ROC of the current production model from MLflow."""
    try:
        client = mlflow.tracking.MlflowClient()
        versions = client.get_latest_versions(MODEL_NAME, stages=["Production"])
        if not versions:
            return 0.0
        run_id = versions[0].run_id
        run = client.get_run(run_id)
        return float(run.data.metrics.get("auc_roc", 0.0))
    except Exception:
        return 0.0


def train_and_register() -> None:
    """
    Full training, evaluation, and MLflow model registration pipeline.
    """
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    print(f"\n{'─'*60}")
    print(f"  Fraud Detection Model Training")
    print(f"  Experiment: {EXPERIMENT_NAME}")
    print(f"  MLflow URI: {MLFLOW_URI}")
    print(f"{'─'*60}\n")

    # ── Generate data ─────────────────────────────────────────────────────────
    print("Generating synthetic training data...")
    df = generate_training_data()
    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y
    )
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}  |  Fraud rate: {y.mean():.1%}")

    # ── MLflow run ────────────────────────────────────────────────────────────
    with mlflow.start_run() as run:
        run_id = run.info.run_id
        print(f"\nMLflow Run ID: {run_id}")

        # Log dataset info
        mlflow.log_params({
            "n_train": len(X_train),
            "n_test": len(X_test),
            "fraud_rate": FRAUD_RATE,
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": 7,
            "random_seed": RANDOM_SEED,
        })

        # ── Train ─────────────────────────────────────────────────────────────
        pipeline = build_model_pipeline()

        # Cross-validation AUC (5-fold stratified)
        print("\nRunning 5-fold cross-validation...")
        cv_scores = cross_val_score(
            pipeline, X_train, y_train,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED),
            scoring="roc_auc",
            n_jobs=-1,
        )
        print(f"  CV AUC-ROC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        mlflow.log_metric("cv_auc_roc_mean", cv_scores.mean())
        mlflow.log_metric("cv_auc_roc_std", cv_scores.std())

        print("\nTraining final model on full training set...")
        pipeline.fit(X_train, y_train)

        # ── Evaluate ──────────────────────────────────────────────────────────
        metrics = evaluate(pipeline, X_test, y_test)
        mlflow.log_metrics(metrics)

        # ── Log model ─────────────────────────────────────────────────────────
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
            input_example=X_test.head(3),
        )

        # Feature importances
        try:
            xgb_model = pipeline.named_steps["classifier"]
            feat_names = FraudFeaturePipeline.FEATURE_NAMES
            importances = dict(zip(feat_names, xgb_model.feature_importances_.tolist()))
            mlflow.log_dict(importances, "feature_importances.json")
            print("\nTop features by importance:")
            for fname, imp in sorted(importances.items(), key=lambda x: -x[1])[:5]:
                print(f"  {fname:<35} {imp:.4f}")
        except Exception as e:
            print(f"  [Warning] Could not log feature importances: {e}")

        print(f"\n✓ Model logged to MLflow (run_id={run_id})")

        # ── Promote to Production if better than champion ─────────────────────
        current_auc = get_current_production_auc()
        new_auc = metrics["auc_roc"]

        if new_auc > current_auc:
            print(f"\n✓ New model AUC ({new_auc:.4f}) > Champion AUC ({current_auc:.4f})")
            print("  Promoting to Production...")
            client = mlflow.tracking.MlflowClient()
            # Get the version that was just registered
            versions = client.get_latest_versions(MODEL_NAME, stages=["None"])
            if versions:
                client.transition_model_version_stage(
                    name=MODEL_NAME,
                    version=versions[-1].version,
                    stage="Production",
                    archive_existing_versions=True,
                )
                print(f"  ✓ Model v{versions[-1].version} is now in Production.")
        else:
            print(f"\n  Challenger AUC ({new_auc:.4f}) ≤ Champion AUC ({current_auc:.4f}). Not promoting.")


if __name__ == "__main__":
    train_and_register()

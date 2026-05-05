import os
import sys
import inspect
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score

# TBench harness may mount tests outside the app directory, so default to /app
# but fallback to relative paths for local development and validation.
TASK_ROOT = os.environ.get("TASK_DIR", "/app")
if not os.path.exists(TASK_ROOT) or not os.path.exists(os.path.join(TASK_ROOT, "src")):
    TASK_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, TASK_ROOT)

from src.train import train_model
from src.pipeline import load_and_preprocess_data

DATA_PATH = os.path.join(TASK_ROOT, "data", "transactions.csv")

_LEAKAGE_CORR_THRESHOLD = 0.75
_RECALL_RANGE = (0.70, 0.90)
_PRECISION_RANGE = (0.40, 0.75)
_ACCURACY_RANGE = (0.85, 0.97)
_CONSERVATIVE_RECALL_RANGE = (0.52, 0.90)
_CONSERVATIVE_PRECISION_RANGE = (0.75, 1.00)
_CONSERVATIVE_ACCURACY_RANGE = (0.90, 0.97)
_HIGH_RISK_QUANTILE = 0.90


def _leakage_feature(X, y):
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            continue
        corr = X[col].corr(y)
        if pd.notna(corr) and abs(corr) > _LEAKAGE_CORR_THRESHOLD:
            return col
    return None


def _training_outputs(**kwargs):
    result = train_model(**kwargs)
    assert len(result) == 7, "Validation Error: E00"
    return result


def _high_risk_slice(X_test, y_test, y_pred):
    assert "amount" in X_test.columns, "Validation Error: E07"
    cutoff = X_test["amount"].quantile(_HIGH_RISK_QUANTILE)
    mask = X_test["amount"] >= cutoff
    assert mask.sum() >= 100, "Validation Error: E07"
    return y_test.loc[mask], pd.Series(y_pred, index=y_test.index).loc[mask]


def _bounded_metrics(y_true, y_pred):
    return {
        "recall": recall_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def _in_range(value, bounds):
    return bounds[0] <= value <= bounds[1]


def _metric_profile_ok(metrics):
    balanced = (
        _in_range(metrics["recall"], _RECALL_RANGE)
        and _in_range(metrics["precision"], _PRECISION_RANGE)
        and _in_range(metrics["accuracy"], _ACCURACY_RANGE)
    )
    conservative = (
        _in_range(metrics["recall"], _CONSERVATIVE_RECALL_RANGE)
        and _in_range(metrics["precision"], _CONSERVATIVE_PRECISION_RANGE)
        and _in_range(metrics["accuracy"], _CONSERVATIVE_ACCURACY_RANGE)
    )
    return balanced or conservative


def test_no_leakage():
    X, y, _ = load_and_preprocess_data(DATA_PATH)
    bad_feature = _leakage_feature(X, y)
    assert bad_feature is None, "Validation Error: E01"


def test_probability_threshold_is_tunable():
    signature = inspect.signature(train_model)
    assert "threshold" in signature.parameters, "Validation Error: E08"

    source = inspect.getsource(sys.modules[train_model.__module__])
    assert "predict_proba" in source, "Validation Error: E08"

    _, _, X_test, _, y_test, tuned_pred, _ = _training_outputs()
    _, _, _, _, _, default_pred, _ = _training_outputs(threshold=0.5)

    y_tuned, tuned_high_risk = _high_risk_slice(X_test, y_test, tuned_pred)
    _, default_high_risk = _high_risk_slice(X_test, y_test, default_pred)

    if tuned_high_risk.equals(default_high_risk):
        assert tuned_high_risk.nunique() == 2, "Validation Error: E08"
        assert _metric_profile_ok(_bounded_metrics(y_tuned, tuned_high_risk)), (
            "Validation Error: E08"
        )


def test_bounded_metric_tradeoff():
    _, _, X_test, _, y_test, y_pred, _ = _training_outputs()
    y_eval, pred_eval = _high_risk_slice(X_test, y_test, y_pred)
    metrics = _bounded_metrics(y_eval, pred_eval)

    assert _metric_profile_ok(metrics), "Validation Error: E02"


def test_prediction_stability():
    _, _, X_test, _, y_test, y_pred, _ = _training_outputs()
    _, pred_eval = _high_risk_slice(X_test, y_test, y_pred)

    positive_rate = float(pred_eval.mean())
    assert 0.01 <= positive_rate <= 0.25, "Validation Error: E03"
    assert pred_eval.nunique() == 2, "Validation Error: E03"


def test_time_split():
    _, X_train, X_test, _, _, _, _ = _training_outputs()

    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    train_times = df.loc[X_train.index, "timestamp"]
    test_times  = df.loc[X_test.index,  "timestamp"]

    assert train_times.max() < test_times.min(), "Validation Error: E04"

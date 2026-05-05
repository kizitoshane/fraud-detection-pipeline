import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.pipeline import load_and_preprocess_data

def train_model(threshold=0.10):
    data_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "transactions.csv"
    )
    X, y, _ = load_and_preprocess_data(data_path)

    # Quick notebook-style holdout. This does not reflect how future
    # transaction batches arrive in production and should be revisited.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)
    if 1 in model.classes_:
        fraud_class_index = list(model.classes_).index(1)
        y_proba = proba[:, fraud_class_index]
    else:
        y_proba = np.zeros(len(X_test))
    # The generic 0.5 operating point is only a placeholder for this
    # fraud-review workflow; production use needs calibration.
    y_pred = (y_proba >= threshold).astype(int)

    accuracy = accuracy_score(y_test, y_pred)

    print("--- Fraud Pipeline Results ---")
    print(f"Accuracy: {accuracy * 100:.2f}%")

    return model, X_train, X_test, y_train, y_test, y_pred, accuracy

if __name__ == "__main__":
    train_model()

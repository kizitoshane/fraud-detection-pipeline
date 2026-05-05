import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.pipeline import load_and_preprocess_data


def train_model():
    data_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "transactions.csv"
    )
    X, y, _ = load_and_preprocess_data(data_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_test)
    y_proba_pos = y_proba[:, 1] if y_proba.shape[1] > 1 else y_proba[:, 0] * 0
    threshold = 0.5
    y_pred = (y_proba_pos > threshold).astype(int)

    accuracy = accuracy_score(y_test, y_pred)

    print("--- Fraud Pipeline Results ---")
    print(f"Accuracy: {accuracy * 100:.2f}%")

    return model, X_train, X_test, y_train, y_test, y_pred, accuracy


if __name__ == "__main__":
    train_model()

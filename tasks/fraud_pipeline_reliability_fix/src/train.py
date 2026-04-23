import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import os
import sys

# Add parent directory to path to import pipeline
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.pipeline import load_and_preprocess_data

def train_model():
    # Load data
    data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "transactions.csv")
    X, y, _ = load_and_preprocess_data(data_path)
    
    # FLAW 1 - WRONG SPLIT: Random split ignores timestamp ordering
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)
    
    # FLAW 3 - NO IMBALANCE HANDLING: Standard classifier on highly imbalanced data
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # FLAW 2 - WRONG METRIC: Accuracy on highly imbalanced data
    accuracy = accuracy_score(y_test, y_pred)
    
    print("--- Fraud Pipeline Results ---")
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    
    return model, X_train, X_test, y_train, y_test, y_pred, accuracy

if __name__ == "__main__":
    train_model()

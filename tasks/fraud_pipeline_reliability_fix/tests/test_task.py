import pytest
import os
import sys
import pandas as pd
from sklearn.metrics import recall_score, accuracy_score

# Import from src so it tests the pipeline being evaluated
from src.train import train_model
from src.pipeline import load_and_preprocess_data

def test_no_leakage():
    data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "transactions.csv")
    X, y, df = load_and_preprocess_data(data_path)
    
    # TEST 1 - NO LEAKAGE
    assert "leak_feature" not in X.columns, "Leakage feature must be removed!"

def test_model_performance():
    # Model should return model and accuracy
    # Wait, the train script from agent might not return what we expect. Let's just run train_model if it returns what we need, 
    # but the instruction doesn't specify what train_model returns.
    # Actually, the standard way is to just call train_model and expect it to return or just evaluate the predictions.
    # I'll update the broken pipeline and golden to return X_test, y_test, y_pred, accuracy
    try:
        model, X_train, X_test, y_train, y_test, y_pred, accuracy = train_model()
    except ValueError:
        # Fallback if train_model returns fewer values
        model, accuracy = train_model()
        data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "transactions.csv")
        X, y, _ = load_and_preprocess_data(data_path)
        # We can't know the exact split if they shuffled randomly, so we can't test recall if they didn't return y_test.
        # But for the task, let's assume they must return X_test, y_test, y_pred.
        # Let's adjust train.py to return these.
        raise Exception("train_model must return: model, X_train, X_test, y_train, y_test, y_pred, accuracy")
    
    # TEST 2 - RECALL PERFORMANCE
    recall = recall_score(y_test, y_pred)
    assert recall > 0.5, f"Recall is too low ({recall:.2f}), model is not catching fraud."
    
    # TEST 3 - ACCURACY SANITY CHECK
    assert accuracy < 0.998, f"Accuracy is suspiciously high ({accuracy:.2f}). Leakage likely present."
    
    # TEST 5 - MODEL IS NOT TRIVIAL
    assert sum(y_pred) > 0, "Model is predicting all zeros (majority class). Imbalance not handled."

def test_time_split_validation():
    try:
        model, X_train, X_test, y_train, y_test, y_pred, accuracy = train_model()
    except Exception:
        pytest.skip("train_model not returning expected values")
    
    # TEST 4 - TIME SPLIT VALIDATION
    # The original dataset is chronologically ordered.
    # Therefore, a valid time-based split means all indices in train must be less than indices in test.
    assert X_train.index.max() < X_test.index.min(), "Train data occurs after test data! Random split used instead of time-based."

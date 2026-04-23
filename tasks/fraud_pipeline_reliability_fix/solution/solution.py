import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, f1_score, accuracy_score
import os

def load_and_preprocess_data(file_path):
    """
    Golden solution for data preprocessing.
    Fixes leakage, missing values, and categorical encoding.
    """
    df = pd.read_csv(file_path)
    
    # FIX 1: Remove data leakage feature if it exists or rather
    # Ensure no leakage feature is created/kept
    if "leak_feature" in df.columns:
        df = df.drop(columns=["leak_feature"])
        
    # FIX 5: Handle missing values properly
    df['location'] = df['location'].fillna('Unknown')
    
    # Proper encoding for categorical variables
    df = pd.get_dummies(df, columns=['location'], drop_first=True)
    
    # Drop irrelevant IDs that don't generalize well for this simple model
    df = df.drop(columns=["transaction_id", "user_id", "merchant_id"])
    
    # Ensure timestamp is datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Return X, y, df
    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"]
    
    return X, y, df

def train_model():
    # Load data
    data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "transactions.csv")
    X, y, df = load_and_preprocess_data(data_path)
    
    # FIX 2: Time-based split
    df = df.sort_values("timestamp")
    X = X.reindex(df.index)
    y = y.reindex(df.index)
    
    # Drop timestamp from X before training
    X = X.drop(columns=["timestamp"])
    
    split_idx = int(0.8 * len(df))
    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]
    
    # FIX 4: Handle class imbalance
    # Use class_weight="balanced"
    model = RandomForestClassifier(random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # FIX 3: Correct metrics (Recall)
    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print("--- Golden Solution Results ---")
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    print(f"Model Recall: {recall * 100:.2f}%")
    print(f"Model F1-Score: {f1 * 100:.2f}%")
    
    return model, X_train, X_test, y_train, y_test, y_pred, accuracy

if __name__ == "__main__":
    train_model()

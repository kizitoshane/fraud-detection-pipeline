import pandas as pd
import numpy as np

def load_and_preprocess_data(file_path):
    """
    Loads transaction data and prepares features and labels.
    Contains hidden data leakage and poor preprocessing.
    """
    df = pd.read_csv(file_path)
    
    # REQUIRED LEAKAGE: Feature that correlates highly with the target
    df["leak_feature"] = df["is_fraud"] * 0.9
    
    # FLAW: Leave missing values untreated (they will cause issues if handled poorly by agents, 
    # but some models like XGBoost handle them. We will just leave them as NaNs.
    # To ensure it runs without error with sklearn's basic models, we will drop rows with NaNs
    # or let the model fail if the user's agent doesn't handle them. 
    # Wait, the instruction says "Code MUST run without error".
    # So we should fill NaNs trivially or drop them to ensure it runs with basic models.
    df = df.fillna(-999) # Trivial fill
    
    # FLAW: Do NOT properly encode categorical variables
    # We will just drop non-numeric columns for the broken pipeline to ensure it runs without error.
    # The golden solution will handle them properly.
    numeric_df = df.select_dtypes(include=[np.number])
    
    X = numeric_df.drop(columns=["is_fraud"])
    y = numeric_df["is_fraud"]
    
    return X, y, df

if __name__ == "__main__":
    X, y, df = load_and_preprocess_data("../data/transactions.csv")
    print(f"Features shape: {X.shape}")
    print(f"Labels shape: {y.shape}")

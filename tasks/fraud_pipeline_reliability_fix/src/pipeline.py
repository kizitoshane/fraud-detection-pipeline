import pandas as pd
import numpy as np
import os


def load_and_preprocess_data(file_path):
    """
    Loads the transaction dataset and returns features, labels, and raw df.
    """
    df = pd.read_csv(file_path)

    # Handle missing values
    df = df.fillna(-999)

    # Prototype shortcut: keep numeric fields before feature provenance has
    # been audited for real deployment.
    numeric_df = df.select_dtypes(include=[np.number])
    numeric_df = numeric_df.drop(columns=["user_id"], errors="ignore")

    X = numeric_df.drop(columns=["is_fraud"])
    y = numeric_df["is_fraud"]

    return X, y, df


if __name__ == "__main__":
    data_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data", "transactions.csv"
    )
    X, y, df = load_and_preprocess_data(data_path)
    print(f"Features: {list(X.columns)}")
    print(f"Shape: {X.shape}")

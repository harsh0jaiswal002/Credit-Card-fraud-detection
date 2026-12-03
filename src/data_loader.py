"""Loads the data and runs basic safety checks."""
import pandas as pd
from config import DATA_PATH, TARGET


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Data file not found at {DATA_PATH}\n"
            "Download creditcard.csv from Kaggle (ULB Credit Card Fraud "
            "Detection) and put it inside the data/ folder."
        )
    return pd.read_csv(DATA_PATH)


def basic_checks(df):
    """Print simple facts about the data."""
    print("Rows, columns      :", df.shape)
    print("Missing values     :", int(df.isna().sum().sum()))
    print("Duplicate rows     :", int(df.duplicated().sum()))
    counts = df[TARGET].value_counts()
    fraud_pct = counts.get(1, 0) / len(df) * 100
    print("Normal transactions:", counts.get(0, 0))
    print("Fraud transactions :", counts.get(1, 0))
    print(f"Fraud percentage   : {fraud_pct:.3f}%")


def load_splits():
    """Load the files made in Part 2. Returns (X, y) for train, val, test."""
    from config import PROCESSED_DIR
    from preprocessing import feature_columns
    out = []
    for name in ("train", "val", "test"):
        path = PROCESSED_DIR / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run 02_prepare_data.py first.")
        d = pd.read_csv(path)
        out.append((d[feature_columns()], d[TARGET]))
    return out

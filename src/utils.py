"""Utility helpers: load dataset and basic EDA plotting helpers."""
from pathlib import Path
import pandas as pd


def load_data(path: str = "data/creditcard.csv") -> pd.DataFrame:
    """Load the Kaggle credit card CSV.

    Defaults to `data/creditcard.csv` in the repo root.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}. Please place the Kaggle CSV at this path.")
    df = pd.read_csv(p)
    return df


def get_feature_target(df):
    """Return (X, y) where y is the `Class` column and X is the rest excluding `Time` and `Class`."""
    if "Class" not in df.columns:
        raise KeyError("Dataframe missing required 'Class' column")
    X = df.drop(columns=["Time", "Class"]) if "Time" in df.columns else df.drop(columns=["Class"])
    y = df["Class"].astype(int)
    return X, y

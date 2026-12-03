"""
Shared data-preparation code. Used by training now, and by the app later,
so the app prepares a transaction in exactly the same way as training did.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import TARGET, TRAIN_FRAC, VAL_FRAC

SCALE_COLS = ["Amount_log", "Hour"]


def add_features(df):
    """Turn Amount and Time into two easier columns."""
    df = df.copy()
    df["Amount_log"] = np.log1p(df["Amount"])      # shrink huge amounts
    df["Hour"] = (df["Time"] / 3600) % 24          # hour of day, 0 to 24
    return df


def time_split(df):
    """Oldest rows -> train, middle -> validation, newest -> test."""
    df = df.sort_values("Time").reset_index(drop=True)
    n = len(df)
    i1 = int(n * TRAIN_FRAC)
    i2 = int(n * (TRAIN_FRAC + VAL_FRAC))
    return df.iloc[:i1].copy(), df.iloc[i1:i2].copy(), df.iloc[i2:].copy()


def fit_scaler(train_df):
    """Learn the scaling from TRAIN only."""
    scaler = StandardScaler()
    scaler.fit(train_df[SCALE_COLS])
    return scaler


def apply_scaler(df, scaler):
    df = df.copy()
    df[SCALE_COLS] = scaler.transform(df[SCALE_COLS])
    return df


def feature_columns():
    """The columns the model will use (no raw Time/Amount, no target)."""
    return [f"V{i}" for i in range(1, 29)] + SCALE_COLS


def split_xy(df):
    return df[feature_columns()], df[TARGET]

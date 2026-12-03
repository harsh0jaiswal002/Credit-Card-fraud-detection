"""Two ways to balance the training data. Used ONLY on train data."""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def random_undersample(X, y, ratio=10, seed=42):
    """Keep every fraud. Keep only ratio x (number of frauds) normal rows."""
    rng = np.random.default_rng(seed)
    fraud_idx = np.flatnonzero(y.values == 1)
    normal_idx = np.flatnonzero(y.values == 0)
    n_keep = min(len(normal_idx), ratio * len(fraud_idx))
    keep_normal = rng.choice(normal_idx, n_keep, replace=False)
    idx = np.sort(np.concatenate([fraud_idx, keep_normal]))
    return X.iloc[idx], y.iloc[idx]


def smote(X, y, target_ratio=0.1, k=5, seed=42):
    """
    SMOTE = make NEW fake frauds that sit between real frauds.
    For each new point: pick a real fraud, pick one of its k nearest fraud
    neighbours, and place the new point somewhere on the line between them.
    Grows frauds until they are target_ratio x the number of normal rows.
    """
    rng = np.random.default_rng(seed)
    X_f = X[y == 1].values
    n_new = int(target_ratio * (y == 0).sum()) - len(X_f)
    if n_new <= 0:
        return X, y
    k = min(k, len(X_f) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X_f)
    neighbours = nn.kneighbors(X_f, return_distance=False)[:, 1:]   # drop itself
    base = rng.integers(0, len(X_f), n_new)
    friend = neighbours[base, rng.integers(0, k, n_new)]
    step = rng.random((n_new, 1))                                   # 0..1 along the line
    new_points = X_f[base] + step * (X_f[friend] - X_f[base])
    X_new = pd.DataFrame(new_points, columns=X.columns)
    X_out = pd.concat([X, X_new], ignore_index=True)
    y_out = pd.concat([y, pd.Series(np.ones(n_new, dtype=int), name=y.name)], ignore_index=True)
    return X_out, y_out

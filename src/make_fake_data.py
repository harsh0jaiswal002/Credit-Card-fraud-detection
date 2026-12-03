"""
ONLY for testing the code when you don't have the real data yet.
Makes a fake file that looks like Kaggle's creditcard.csv.
Do NOT use this for your real results.
"""
import numpy as np
import pandas as pd
from config import DATA_PATH

rng = np.random.default_rng(0)
n, n_fraud = 50_000, 90
y = np.zeros(n, dtype=int)
y[rng.choice(n, n_fraud, replace=False)] = 1

data = {"Time": np.sort(rng.uniform(0, 172_792, n))}
for i in range(1, 29):
    col = rng.normal(0, 1, n)
    if i in (3, 10, 12, 14, 17):          # make a few columns differ for fraud
        col[y == 1] += rng.normal(-1.2, 1, n_fraud)
    data[f"V{i}"] = col
amount = rng.lognormal(3.2, 1.4, n)
amount[y == 1] *= 1.5
data["Amount"] = amount.round(2)
data["Class"] = y

DATA_PATH.parent.mkdir(exist_ok=True)
pd.DataFrame(data).to_csv(DATA_PATH, index=False)
print("Fake data saved to", DATA_PATH)

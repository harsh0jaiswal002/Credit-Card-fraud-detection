"""
PART 8 (setup): makes a small demo file for the app and checks everything is ready.
Takes up to 15 frauds + 85 normal transactions from the TEST part of the data.
Run:  python src/08_prepare_app.py
"""
import numpy as np
import pandas as pd
from config import ROOT, TARGET, MODEL_DIR, RANDOM_STATE
from data_loader import load_data
from preprocessing import add_features, time_split

REQUIRED = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

raw = add_features(load_data().drop_duplicates())
_, _, test = time_split(raw)
fraud = test[test[TARGET] == 1]
normal = test[test[TARGET] == 0]
f = fraud.sample(min(15, len(fraud)), random_state=RANDOM_STATE)
n = normal.sample(100 - len(f), random_state=RANDOM_STATE)
sample = pd.concat([f, n]).sample(frac=1, random_state=RANDOM_STATE)[REQUIRED + [TARGET]]
path = ROOT / "app" / "sample_transactions.csv"
sample.to_csv(path, index=False)
print(f"Saved {len(sample)} demo transactions ({int(sample[TARGET].sum())} frauds) to {path}")

needed = ["final_model.joblib", "final_settings.json", "scaler.joblib", "explain_background.joblib"]
missing = [x for x in needed if not (MODEL_DIR / x).exists()]
print("Model files:", "all present" if not missing else f"MISSING {missing} - run Parts 2 to 7 first")
print("Now start the app with:  streamlit run app/streamlit_app.py")

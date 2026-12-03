"""
PART 2: Clean, create features, split by time, scale, and save.
Run:  python src/02_prepare_data.py
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import TARGET, PROCESSED_DIR, MODEL_DIR, FIG_DIR
from data_loader import load_data
from preprocessing import (add_features, time_split, fit_scaler,
                           apply_scaler, feature_columns)

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load and remove exact copies
df = load_data()
before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows ({before} -> {len(df)})")

# 2. New columns (Amount_log, Hour)
df = add_features(df)

# 3. Split by time
train, val, test = time_split(df)

# 4. Safety check: the splits must not overlap in time
assert train["Time"].max() <= val["Time"].min()
assert val["Time"].max() <= test["Time"].min()

# 5. Scale: learn from train only, then apply to all three
scaler = fit_scaler(train)
train_s, val_s, test_s = (apply_scaler(d, scaler) for d in (train, val, test))

# 6. Report
print("\n=== SPLIT SUMMARY ===")
print(f"{'set':<11}{'rows':>9}{'frauds':>9}{'fraud %':>10}")
for name, d in [("train", train), ("validation", val), ("test", test)]:
    print(f"{name:<11}{len(d):>9}{int(d[TARGET].sum()):>9}{d[TARGET].mean()*100:>9.3f}%")
print("\nColumns the model will use:", len(feature_columns()))

# 7. Save
cols = feature_columns() + [TARGET]
for name, d in [("train", train_s), ("val", val_s), ("test", test_s)]:
    d[cols].to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
print("Saved files in:", PROCESSED_DIR, "and the scaler in", MODEL_DIR)

# 8. Picture: where do the splits fall, and where are the frauds?
fig, ax = plt.subplots(figsize=(8, 3))
for d, name, color in [(train, "Train", "#BFD7EA"), (val, "Validation", "#F6E0A4"), (test, "Test", "#F2B8B5")]:
    ax.axvspan(d["Time"].min() / 3600, d["Time"].max() / 3600, color=color, label=name)
fr = df[df[TARGET] == 1]
ax.scatter(fr["Time"] / 3600, [0.5] * len(fr), s=12, color="#B22222", zorder=3, label="Fraud")
ax.set_yticks([]); ax.set_xlabel("Hours since first transaction")
ax.set_title("Time-based split: past -> future")
ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.3), frameon=False)
fig.tight_layout(); fig.savefig(FIG_DIR / "05_time_split.png", dpi=150, bbox_inches="tight")
print("Picture saved: 05_time_split.png")

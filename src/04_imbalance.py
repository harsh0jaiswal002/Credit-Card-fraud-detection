"""
PART 4: Fixing the imbalance. Four strategies x two models.
  none          : do nothing (baseline)
  class weights : tell the model a missed fraud is a bigger mistake
  undersample   : throw away most normal rows (keep 10 normal per fraud)
  SMOTE         : make new fake frauds until frauds = 10% of normal rows
Scored on VALIDATION. Resampling touches TRAIN only.
Run:  python src/04_imbalance.py
"""
import json
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from config import MODEL_DIR, FIG_DIR, RANDOM_STATE, ROOT
from data_loader import load_splits
from evaluation import evaluate
from resampling import random_undersample, smote

(X_train, y_train), (X_val, y_val), _test_locked = load_splits()
print(f"Train: {len(X_train)} rows, {int(y_train.sum())} frauds | "
      f"Validation: {len(X_val)} rows, {int(y_val.sum())} frauds\n")


def make_model(kind, balanced):
    cw = "balanced" if balanced else None
    if kind == "Logistic Regression":
        return LogisticRegression(max_iter=1000, class_weight=cw, random_state=RANDOM_STATE)
    return RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=2,
                                  class_weight=cw, n_jobs=-1, random_state=RANDOM_STATE)


def get_data(strategy):
    if strategy == "Undersampling":
        return (*random_undersample(X_train, y_train, ratio=10, seed=RANDOM_STATE), False)
    if strategy == "SMOTE":
        return (*smote(X_train, y_train, target_ratio=0.1, seed=RANDOM_STATE), False)
    return X_train, y_train, strategy == "Class weights"


strategies = ["Nothing", "Class weights", "Undersampling", "SMOTE"]
rows, best = [], {"pr_auc": -1}
for kind in ["Logistic Regression", "Random Forest"]:
    for strat in strategies:
        Xs, ys, balanced = get_data(strat)
        model = make_model(kind, balanced).fit(Xs, ys)
        proba = model.predict_proba(X_val)[:, 1]
        r = evaluate(f"{kind} + {strat}", y_val, proba)
        r.update(kind=kind, strategy=strat, train_rows=len(Xs), train_frauds=int(ys.sum()))
        rows.append(r)
        print(f"done: {r['model']:<42} train rows {len(Xs):>7}")
        if r["pr_auc"] > best["pr_auc"]:
            best = {"pr_auc": r["pr_auc"], "name": r["model"], "model": model}

res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "results_part4.csv", index=False)
joblib.dump(best["model"], MODEL_DIR / "part4_best.joblib")
json.dump({"name": best["name"]}, open(MODEL_DIR / "part4_best.json", "w"))

pd.set_option("display.width", 200)
print("\n=== VALIDATION SCORES (threshold 0.5 for precision/recall) ===")
print(res[["model", "precision", "recall", "pr_auc", "roc_auc", "recall_top1pct"]].round(3).to_string(index=False))
print(f"\nBest by PR-AUC: {best['name']}  (saved as models/part4_best.joblib)")

# ---- Picture ----
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
colors = {"Logistic Regression": "#3B6FB6", "Random Forest": "#D64545"}
w = 0.38
for ax, col, title in [(axes[0], "pr_auc", "PR-AUC (higher is better)"),
                       (axes[1], "recall", "Recall at threshold 0.5")]:
    for i, kind in enumerate(colors):
        sub = res[res.kind == kind].set_index("strategy").loc[strategies]
        ax.bar([x + (i - 0.5) * w for x in range(4)], sub[col], w, label=kind, color=colors[kind])
    ax.set_xticks(range(4), ["Nothing", "Class\nweights", "Under-\nsampling", "SMOTE"])
    ax.set_title(title, fontsize=11); ax.set_ylim(0, 1)
axes[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG_DIR / "08_imbalance_compare.png", dpi=150); plt.close(fig)
print("Picture saved: 08_imbalance_compare.png")

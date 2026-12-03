"""
PART 5: Better models.
  XGBoost (plain)      : boosting = trees that fix each other's mistakes
  XGBoost (weighted)   : same, but missed frauds count more
  Isolation Forest     : finds "odd ones out" WITHOUT using the fraud labels
Compared with the best model from Part 4. Scored on VALIDATION.
Run:  python src/05_better_models.py
"""
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from config import MODEL_DIR, FIG_DIR, RANDOM_STATE, ROOT
from data_loader import load_splits
from evaluation import evaluate, recall_at_top_percent

(X_train, y_train), (X_val, y_val), _test_locked = load_splits()
n_neg, n_pos = int((y_train == 0).sum()), int((y_train == 1).sum())
print(f"Train: {len(X_train)} rows, {n_pos} frauds | Validation: {len(X_val)} rows, {int(y_val.sum())} frauds\n")


def make_xgb(weight):
    return XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=weight, eval_metric="aucpr",
        tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE)


def ms_per_row(model, n=200):
    t0 = time.time()
    for i in range(n):
        model.predict_proba(X_val.iloc[[i]])
    return (time.time() - t0) / n * 1000


rows, probas, trained = [], {}, {}

# --- Part 4's winner, for reference ---
p4 = joblib.load(MODEL_DIR / "part4_best.joblib")
p4_name = "Part 4 best: " + json.load(open(MODEL_DIR / "part4_best.json"))["name"]
probas[p4_name] = p4.predict_proba(X_val)[:, 1]
r = evaluate(p4_name, y_val, probas[p4_name]); r["ms_per_transaction"] = ms_per_row(p4); rows.append(r)

# --- XGBoost, plain and weighted ---
for name, weight in [("XGBoost (plain)", 1), ("XGBoost (weighted)", n_neg / n_pos)]:
    t0 = time.time()
    m = make_xgb(weight).fit(X_train, y_train)
    sec = time.time() - t0
    trained[name] = m
    probas[name] = m.predict_proba(X_val)[:, 1]
    r = evaluate(name, y_val, probas[name]); r["ms_per_transaction"] = ms_per_row(m); r["train_seconds"] = sec
    rows.append(r)
    print(f"trained {name:<20} in {sec:5.1f}s")

# --- Isolation Forest: never sees the labels ---
iso = IsolationForest(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1).fit(X_train)
score = -iso.score_samples(X_val)            # bigger = more unusual
probas["Isolation Forest"] = score
rows.append({"model": "Isolation Forest", "pr_auc": average_precision_score(y_val, score),
             "roc_auc": roc_auc_score(y_val, score),
             "recall_top1pct": recall_at_top_percent(y_val, score, 1.0)})
joblib.dump(iso, MODEL_DIR / "isolation_forest.joblib")

res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "results_part5.csv", index=False)

# save the better XGBoost for Part 6
best_x = max(trained, key=lambda n: res.loc[res.model == n, "pr_auc"].iloc[0])
joblib.dump(trained[best_x], MODEL_DIR / "xgb_best.joblib")
json.dump({"name": best_x}, open(MODEL_DIR / "xgb_best.json", "w"))

pd.set_option("display.width", 220)
print("\n=== VALIDATION SCORES ===")
print(res[["model", "precision", "recall", "pr_auc", "roc_auc", "recall_top1pct", "ms_per_transaction"]]
      .round(3).to_string(index=False))
print(f"\nBetter XGBoost: {best_x} (saved as models/xgb_best.joblib)")
print("Isolation Forest never used fraud labels (so precision/recall at 0.5 do not apply).")

# ---- Picture: PR curves ----
fig, ax = plt.subplots(figsize=(6.4, 4.6))
styles = {p4_name: ("#888888", "--"), "XGBoost (plain)": ("#3B6FB6", "-"),
          "XGBoost (weighted)": ("#D64545", "-"), "Isolation Forest": ("#4C9F70", "-")}
for name, (color, ls) in styles.items():
    p, rc, _ = precision_recall_curve(y_val, probas[name])
    ap = res.loc[res.model == name, "pr_auc"].iloc[0]
    label = name.replace("Part 4 best: ", "Part 4 best: ")
    ax.plot(rc, p, color=color, ls=ls, lw=2, label=f"{label} ({ap:.2f})")
ax.set_xlabel("Recall (frauds caught)"); ax.set_ylabel("Precision (alerts that were real)")
ax.set_title("Precision-Recall curves, validation set"); ax.set_ylim(0, 1.02)
ax.legend(fontsize=7.5, loc="upper right")
fig.tight_layout(); fig.savefig(FIG_DIR / "09_pr_compare.png", dpi=150); plt.close(fig)
print("Picture saved: 09_pr_compare.png")

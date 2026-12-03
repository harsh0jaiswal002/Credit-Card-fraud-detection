"""
PART 3: First models and how to score them.
Trains: Dummy ("always normal"), Logistic Regression, Random Forest.
Scores on the VALIDATION set only. The test set stays locked until the end.
Run:  python src/03_baseline_models.py
"""
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve

from config import MODEL_DIR, FIG_DIR, RANDOM_STATE, ROOT
from data_loader import load_splits
from evaluation import evaluate

(X_train, y_train), (X_val, y_val), _test_locked = load_splits()   # test not used here
print(f"Train: {len(X_train)} rows, {int(y_train.sum())} frauds")
print(f"Validation: {len(X_val)} rows, {int(y_val.sum())} frauds\n")

models = {
    "Dummy (always normal)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                            random_state=RANDOM_STATE),
}

results, probas = [], {}
for name, model in models.items():
    t0 = time.time()
    model.fit(X_train, y_train)
    train_sec = time.time() - t0

    probas[name] = model.predict_proba(X_val)[:, 1]
    row = evaluate(name, y_val, probas[name])

    # speed: time to score ONE transaction at a time (average of 200)
    t0 = time.time()
    for i in range(200):
        model.predict_proba(X_val.iloc[[i]])
    row["ms_per_transaction"] = (time.time() - t0) / 200 * 1000
    row["train_seconds"] = train_sec
    results.append(row)
    print(f"{name:<24} trained in {train_sec:5.1f}s")

res = pd.DataFrame(results)
res.to_csv(ROOT / "reports" / "results_part3.csv", index=False)
joblib.dump(models["Logistic Regression"], MODEL_DIR / "logreg_baseline.joblib")
joblib.dump(models["Random Forest"], MODEL_DIR / "rf_baseline.joblib")

pd.set_option("display.width", 200)
print("\n=== SCORES ON VALIDATION SET (threshold = 0.5) ===")
print(res[["model", "accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc"]].round(3).to_string(index=False))
print("\n=== CONFUSION NUMBERS ===")
print(res[["model", "TP", "FP", "FN", "TN"]].to_string(index=False))
print("\n=== SPEED ===")
print(res[["model", "ms_per_transaction"]].round(2).to_string(index=False))

# ---- Picture 1: Precision-Recall curves ----
fig, ax = plt.subplots(figsize=(6, 4.5))
for name, color in [("Logistic Regression", "#3B6FB6"), ("Random Forest", "#D64545")]:
    p, r, _ = precision_recall_curve(y_val, probas[name])
    ap = res.loc[res.model == name, "pr_auc"].iloc[0]
    ax.plot(r, p, color=color, lw=2, label=f"{name} (PR-AUC {ap:.2f})")
ax.axhline(y_val.mean(), color="gray", ls="--", label=f"Guessing ({y_val.mean():.3f})")
ax.set_xlabel("Recall (frauds caught)"); ax.set_ylabel("Precision (alerts that were real)")
ax.set_title("Precision-Recall curve"); ax.set_ylim(0, 1.02); ax.legend(loc="upper right")
fig.tight_layout(); fig.savefig(FIG_DIR / "06_pr_curve.png", dpi=150); plt.close(fig)

# ---- Picture 2: Confusion matrices ----
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
for ax, name in zip(axes, ["Logistic Regression", "Random Forest"]):
    r = res[res.model == name].iloc[0]
    m = np.array([[r.TN, r.FP], [r.FN, r.TP]])
    ax.imshow(np.log1p(m), cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(m[i, j]):,}", ha="center", va="center", fontsize=13,
                    color="white" if np.log1p(m[i, j]) > np.log1p(m).max() * 0.6 else "black")
    ax.set_xticks([0, 1], ["Said normal", "Said fraud"]); ax.set_yticks([0, 1], ["Really normal", "Really fraud"])
    ax.set_title(name, fontsize=11)
fig.tight_layout(); fig.savefig(FIG_DIR / "07_confusion.png", dpi=150); plt.close(fig)
print("\nPictures saved: 06_pr_curve.png, 07_confusion.png")

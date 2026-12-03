"""
PART 7: Explain the final model.
  Global: which columns matter most overall?
  Local : why was THIS transaction flagged (or missed)?
Uses the VALIDATION set only. The test set stays closed after Part 6.
Run:  python src/07_explain.py
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import MODEL_DIR, FIG_DIR, ROOT, RANDOM_STATE
from data_loader import load_splits
from explain import Explainer, top_reasons

(X_train, y_train), (X_val, y_val), _test_locked = load_splits()
model = joblib.load(MODEL_DIR / "final_model.joblib")
settings = json.load(open(MODEL_DIR / "final_settings.json"))
thr = settings["threshold"]
print(f"Final model: {settings['model']} | threshold {thr}")

# the training average is saved so the app can explain a single transaction later
bg_mean = X_train.mean()
joblib.dump(bg_mean, MODEL_DIR / "explain_background.joblib")

exp = Explainer(model, background_mean=bg_mean.values)
names = list(X_val.columns)
print(f"Explanation method: {exp.kind} ({exp.space})")

# ---- a sample: all frauds + 5000 random rows ----
rng = np.random.default_rng(RANDOM_STATE)
idx = np.union1d(np.flatnonzero(y_val.values == 1),
                 rng.choice(len(X_val), size=min(5000, len(X_val)), replace=False))
Xs, ys = X_val.iloc[idx], y_val.iloc[idx]
V = exp.values(Xs)
gap = exp.check(Xs)
print(f"Check (base + pushes = model's own probability): max difference = {gap:.2e}")

# ---- GLOBAL importance ----
imp = pd.Series(np.abs(V).mean(axis=0), index=names).sort_values(ascending=False)
imp.to_csv(ROOT / "reports" / "global_importance.csv", header=["mean_abs_push"])
print("\nTop 10 columns by average push:")
print(imp.head(10).round(3).to_string())

top = list(imp.head(10).index)
fig, ax = plt.subplots(figsize=(6, 4))
ax.barh(top[::-1], imp[top][::-1], color="#3B6FB6")
ax.set_xlabel(f"Average size of push ({exp.space})")
ax.set_title("Which columns matter most?")
fig.tight_layout(); fig.savefig(FIG_DIR / "12_global_importance.png", dpi=150); plt.close(fig)

# ---- DOT PLOT (direction + value) ----
top8 = list(imp.head(8).index)
fig, ax = plt.subplots(figsize=(6.6, 4.4))
for row, f in enumerate(top8[::-1]):
    j = names.index(f)
    xv = Xs[f].values
    lo, hi = np.percentile(xv, [2, 98])
    col = np.clip((xv - lo) / (hi - lo + 1e-9), 0, 1)
    ax.scatter(V[:, j], row + rng.uniform(-0.28, 0.28, len(xv)), c=col, cmap="coolwarm", s=7, alpha=0.7)
ax.set_yticks(range(len(top8)), top8[::-1]); ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel(f"Push on fraud chance ({exp.space}):  left = toward normal,  right = toward fraud")
ax.set_title("Direction of the push (colour = column value: blue low, red high)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG_DIR / "13_dot_plot.png", dpi=150); plt.close(fig)

# ---- LOCAL examples (validation set) ----
proba = model.predict_proba(X_val)[:, 1]
p = pd.Series(proba, index=X_val.index)
cases = {}
caught = p[(y_val == 1) & (p >= thr)]
if len(caught): cases["Fraud we CAUGHT"] = caught.idxmax()
false_alarm = p[(y_val == 0) & (p >= thr)]
if len(false_alarm): cases["FALSE ALARM"] = false_alarm.idxmax()
missed = p[(y_val == 1) & (p < thr)]
if len(missed): cases["Fraud we MISSED"] = missed.idxmax()

fig, axes = plt.subplots(1, len(cases), figsize=(5.2 * len(cases), 3.8), squeeze=False)
for ax, (title, i) in zip(axes[0], cases.items()):
    pos = X_val.index.get_loc(i)
    c = exp.values(X_val.iloc[[pos]])[0]
    reasons = top_reasons(c, X_val.iloc[pos].values, names, n=6)
    labels = [f"{n} = {v:.2f}" for n, v, _ in reasons][::-1]
    pushes = [s for _, _, s in reasons][::-1]
    ax.barh(labels, pushes, color=["#D64545" if s > 0 else "#3B6FB6" for s in pushes])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(f"{title}\nfraud chance {p[i]:.2f} (threshold {thr:.2f})", fontsize=10)
    print(f"\n{title}: chance {p[i]:.3f}")
    for n, v, s in reasons[:4]:
        print(f"   {n:<11} value {v:>7.2f}   push {s:+.2f}  ({'toward fraud' if s > 0 else 'toward normal'})")
fig.supxlabel("Red = pushes toward fraud, blue = pushes toward normal", fontsize=9)
fig.tight_layout(); fig.savefig(FIG_DIR / "14_local_examples.png", dpi=150); plt.close(fig)
print("\nPictures saved: 12_global_importance.png, 13_dot_plot.png, 14_local_examples.png")

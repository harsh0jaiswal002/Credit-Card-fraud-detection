"""
PART 6: Choose the threshold using money, then take the final exam (test set).

Money rules (set in config.py):
  - a MISSED fraud costs the full transaction Amount
  - every ALERT (real or false) costs ALERT_COST to check
Steps:
  1. Pick the best model using VALIDATION PR-AUC.
  2. Try many thresholds on VALIDATION; keep the one with the lowest total cost.
  3. Only now, use the TEST set - once - to report the honest result.
Run:  python src/06_cost_threshold.py     (run the test step only once!)
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score

from config import MODEL_DIR, FIG_DIR, ROOT, TARGET, ALERT_COST
from data_loader import load_data, load_splits
from preprocessing import add_features, time_split

# ---------- load the three splits + their ORIGINAL (unscaled) amounts ----------
(X_train, y_train), (X_val, y_val), (X_test, y_test) = load_splits()
raw = add_features(load_data().drop_duplicates())
_, raw_val, raw_test = time_split(raw)
# safety check: same rows, same order as the processed files
assert (raw_val[TARGET].values == y_val.values).all(), "Validation rows do not match Part 2 files"
assert (raw_test[TARGET].values == y_test.values).all(), "Test rows do not match Part 2 files"
amount_val, amount_test = raw_val["Amount"].values, raw_test["Amount"].values


# ---------- cost helpers ----------
def total_cost(y, amount, flagged, alert_cost):
    y = np.asarray(y)
    missed = (y == 1) & (~flagged)
    return amount[missed].sum() + alert_cost * flagged.sum()


def no_model_cost(y, amount):
    return amount[np.asarray(y) == 1].sum()          # we flag nothing, lose every fraud


GRID = np.round(np.arange(0.01, 1.0, 0.005), 3)


def best_threshold(y, amount, proba, alert_cost):
    costs = np.array([total_cost(y, amount, proba >= t, alert_cost) for t in GRID])
    tied = GRID[np.isclose(costs, costs.min())]
    return float(np.median(tied)), costs               # middle of the best zone = steadier choice


def summarize(label, y, amount, proba, thr, alert_cost):
    flagged = proba >= thr
    y = np.asarray(y)
    tp = int((flagged & (y == 1)).sum()); fp = int((flagged & (y == 0)).sum())
    fn = int((~flagged & (y == 1)).sum())
    cost, base = total_cost(y, amount, flagged, alert_cost), no_model_cost(y, amount)
    return {"setting": label, "threshold": thr, "alerts": tp + fp, "frauds_caught": tp,
            "frauds_missed": fn, "false_alarms": fp,
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "total_cost": cost, "saved_vs_no_model": base - cost,
            "saved_pct": (base - cost) / base * 100 if base else 0}


# ---------- 1. pick the model (validation PR-AUC) ----------
cands = {}
p4 = json.load(open(MODEL_DIR / "part4_best.json"))["name"]
cands[f"Part 4: {p4}"] = joblib.load(MODEL_DIR / "part4_best.joblib")
xg = json.load(open(MODEL_DIR / "xgb_best.json"))["name"]
cands[xg] = joblib.load(MODEL_DIR / "xgb_best.joblib")
val_scores = {n: average_precision_score(y_val, m.predict_proba(X_val)[:, 1]) for n, m in cands.items()}
for n, s in val_scores.items():
    print(f"validation PR-AUC  {s:.3f}  {n}")
chosen = max(val_scores, key=val_scores.get)
model = cands[chosen]
print(f"\nChosen model: {chosen}")
proba_val = model.predict_proba(X_val)[:, 1]

# ---------- 2. pick the threshold on validation ----------
thr, cost_curve = best_threshold(y_val, amount_val, proba_val, ALERT_COST)
print(f"Best threshold on validation: {thr}  (alert cost = {ALERT_COST})")

print("\n--- If the alert cost were different (validation only) ---")
for ac in [2, 10, 50]:
    t, _ = best_threshold(y_val, amount_val, proba_val, ac)
    s = summarize(f"alert cost {ac}", y_val, amount_val, proba_val, t, ac)
    print(f"alert cost {ac:>3}: threshold {t:.3f}, alerts {s['alerts']:>4}, "
          f"caught {s['frauds_caught']}/{s['frauds_caught'] + s['frauds_missed']}, saved {s['saved_pct']:.0f}%")

# ---------- picture: cost vs threshold ----------
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(GRID, cost_curve, color="#3B6FB6", lw=2)
ax.axhline(no_model_cost(y_val, amount_val), color="gray", ls="--", label="No model")
ax.axvline(0.5, color="#999999", ls=":", label="Default 0.5")
ax.axvline(thr, color="#D64545", lw=2, label=f"Chosen {thr:.2f}")
ax.set_xlabel("Threshold"); ax.set_ylabel("Total cost (validation)")
ax.set_title("Cost of mistakes at each threshold"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG_DIR / "10_cost_curve.png", dpi=150); plt.close(fig)

# ---------- 3. FINAL EXAM on the test set (once) ----------
proba_test = model.predict_proba(X_test)[:, 1]
final = pd.DataFrame([
    summarize("Default threshold 0.5", y_test, amount_test, proba_test, 0.5, ALERT_COST),
    summarize("Chosen threshold", y_test, amount_test, proba_test, thr, ALERT_COST),
])
base_test = no_model_cost(y_test, amount_test)
final.to_csv(ROOT / "reports" / "results_part6_test.csv", index=False)
pd.set_option("display.width", 220)
print("\n=== FINAL TEST RESULT ===")
print(f"No model: every fraud is lost -> cost {base_test:,.0f}")
print(final.round(3).to_string(index=False))
print(f"\nPR-AUC on test: {average_precision_score(y_test, proba_test):.3f}")

# ---------- picture: savings ----------
fig, ax = plt.subplots(figsize=(6, 4))
labels = ["No model", "Threshold 0.5", f"Chosen {thr:.2f}"]
vals = [base_test, final.total_cost[0], final.total_cost[1]]
bars = ax.bar(labels, vals, color=["#999999", "#E0A030", "#4C9F70"])
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=10)
ax.set_ylabel("Total cost (test set)"); ax.set_title("Money lost: lower is better")
ax.set_ylim(0, max(vals) * 1.15)
fig.tight_layout(); fig.savefig(FIG_DIR / "11_savings.png", dpi=150); plt.close(fig)

# ---------- save for the app (Part 8) ----------
joblib.dump(model, MODEL_DIR / "final_model.joblib")
json.dump({"model": chosen, "threshold": thr, "alert_cost": ALERT_COST},
          open(MODEL_DIR / "final_settings.json", "w"), indent=2)
print("\nSaved: models/final_model.joblib and models/final_settings.json")

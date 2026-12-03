"""
All the app's logic (no screen code here, so it can be tested on its own).
Takes raw transactions (Kaggle format) and returns fraud chance, decision, reasons.
"""
import sys
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import MODEL_DIR                                   # noqa: E402
from preprocessing import add_features, apply_scaler, feature_columns   # noqa: E402
from explain import Explainer, top_reasons                      # noqa: E402

REQUIRED = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
NEEDED_FILES = ["final_model.joblib", "final_settings.json",
                "scaler.joblib", "explain_background.joblib"]
FRIENDLY = {"Amount_log": "Amount", "Hour": "Hour of day"}


class Artifacts:
    pass


def load_artifacts():
    missing = [f for f in NEEDED_FILES if not (MODEL_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            "These files are missing from models/: " + ", ".join(missing) +
            "\nRun Parts 2 to 7 first (src/02 ... src/07).")
    a = Artifacts()
    a.model = joblib.load(MODEL_DIR / "final_model.joblib")
    a.scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    a.settings = json.load(open(MODEL_DIR / "final_settings.json"))
    a.threshold = float(a.settings["threshold"])
    a.alert_cost = float(a.settings["alert_cost"])
    a.model_name = a.settings["model"]
    bg = joblib.load(MODEL_DIR / "explain_background.joblib")
    a.explainer = Explainer(a.model, background_mean=bg.values)
    return a


def missing_columns(df):
    return [c for c in REQUIRED if c not in df.columns]


def prepare(df_raw, art):
    """Raw rows -> the exact columns the model was trained on."""
    d = add_features(df_raw[REQUIRED])
    d = apply_scaler(d, art.scaler)
    return d[feature_columns()]


def score(df_raw, art, threshold=None):
    """Returns (table with fraud_chance + alert, prepared X)."""
    thr = art.threshold if threshold is None else threshold
    X = prepare(df_raw, art)
    out = df_raw.copy()
    out["fraud_chance"] = art.model.predict_proba(X)[:, 1]
    out["alert"] = out["fraud_chance"] >= thr
    return out, X


def _shown_value(name, raw_row, x_value):
    """Show Amount and Hour in normal units, not scaled units."""
    if name == "Amount_log":
        return float(raw_row["Amount"])
    if name == "Hour":
        return float((raw_row["Time"] / 3600) % 24)
    return float(x_value)


def reasons_for_row(art, X, df_raw, pos, n=3):
    """Top n reasons for the row at position `pos`: list of (name, value, push)."""
    contribs = art.explainer.values(X.iloc[[pos]])[0]
    names = list(X.columns)
    out = []
    for name, xv, push in top_reasons(contribs, X.iloc[pos].values, names, n=n):
        out.append((FRIENDLY.get(name, name), _shown_value(name, df_raw.iloc[pos], xv), push))
    return out


def add_reason_text(out, X, df_raw, art, n=3):
    """Adds a short 'reasons' sentence for rows that raised an alert."""
    out = out.copy()
    out["reasons"] = ""
    for pos in np.flatnonzero(out["alert"].values):
        parts = [f"{nm} = {val:.2f} ({'toward fraud' if p > 0 else 'toward normal'})"
                 for nm, val, p in reasons_for_row(art, X, df_raw, pos, n)]
        out.iloc[pos, out.columns.get_loc("reasons")] = "; ".join(parts)
    return out


def money_summary(out, art):
    """Only if the file has a 'Class' column (the true answers)."""
    if "Class" not in out.columns:
        return None
    y = out["Class"].values
    flagged = out["alert"].values
    amt = out["Amount"].values
    tp = int(((y == 1) & flagged).sum())
    fn = int(((y == 1) & ~flagged).sum())
    fp = int(((y == 0) & flagged).sum())
    cost = amt[(y == 1) & ~flagged].sum() + art.alert_cost * flagged.sum()
    base = amt[y == 1].sum()
    return {"frauds_caught": tp, "frauds_missed": fn, "false_alarms": fp,
            "cost": float(cost), "no_model_cost": float(base),
            "saved": float(base - cost)}


def what_if(df_raw, pos, art, new_amount=None, new_hour=None):
    """Score one row again after changing its Amount and/or hour of day."""
    row = df_raw.iloc[[pos]].copy()
    if new_amount is not None:
        row["Amount"] = float(new_amount)
    if new_hour is not None:
        day_start = np.floor(row["Time"].iloc[0] / 86400) * 86400
        row["Time"] = day_start + float(new_hour) * 3600
    out, X = score(row, art)
    return float(out["fraud_chance"].iloc[0]), row, X

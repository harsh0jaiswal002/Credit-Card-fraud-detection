"""Scoring helpers used by every model in the project."""
import numpy as np
from sklearn.metrics import (precision_score, recall_score, f1_score, accuracy_score,
                             average_precision_score, roc_auc_score, confusion_matrix)


def recall_at_top_percent(y_true, score, pct=1.0):
    """Look only at the top pct% most suspicious rows. What share of frauds are inside?"""
    y_true = np.asarray(y_true)
    n_top = max(1, int(round(len(score) * pct / 100)))
    top = np.argsort(-np.asarray(score))[:n_top]
    return y_true[top].sum() / max(1, y_true.sum())


def evaluate(name, y_true, proba, threshold=0.5):
    """Score one model. `proba` = the model's fraud probability for each row."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
        "recall_top1pct": recall_at_top_percent(y_true, proba, 1.0),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }

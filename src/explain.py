"""
Explanations: for each transaction, how much did each column push the
fraud chance UP (+) or DOWN (-)?

- Logistic Regression: done by hand (exact, no library needed).
- Tree models (XGBoost, Random Forest): uses the SHAP library (TreeExplainer).
The app in Part 8 reuses this file.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def to_fraud_values(sv):
    """SHAP returns different shapes in different versions. Make it (rows, features)."""
    if isinstance(sv, list):                      # old shap + random forest: [normal, fraud]
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    if sv.ndim == 3:                              # new shap + random forest: (rows, features, 2)
        return sv[:, :, 1]
    return sv                                     # XGBoost: (rows, features)


class Explainer:
    def __init__(self, model, background_mean=None):
        self.model = model
        if isinstance(model, LogisticRegression):
            if background_mean is None:
                raise ValueError("Logistic Regression needs the training-data average (background_mean).")
            self.kind = "linear"
            self.coef = model.coef_[0]
            self.mean = np.asarray(background_mean, dtype=float)
            self.base = float(model.intercept_[0] + self.coef @ self.mean)
            self.space = "log-odds"
        else:
            import shap                              # only needed for tree models
            self.kind = "tree"
            self.tree = shap.TreeExplainer(model)
            self.base = float(np.atleast_1d(self.tree.expected_value)[-1])
            self.space = "probability" if isinstance(model, RandomForestClassifier) else "log-odds"

    def values(self, X):
        """Contribution of every column for every row. Shape (rows, columns)."""
        if self.kind == "linear":
            return (np.asarray(X, dtype=float) - self.mean) * self.coef
        return to_fraud_values(self.tree.shap_values(X))

    def to_probability(self, total):
        total = np.asarray(total, dtype=float)
        return 1 / (1 + np.exp(-total)) if self.space == "log-odds" else total

    def check(self, X):
        """Base + all contributions should give back the model's own probability."""
        rebuilt = self.to_probability(self.base + self.values(X).sum(axis=1))
        real = self.model.predict_proba(X)[:, 1]
        return float(np.max(np.abs(rebuilt - real)))


def top_reasons(contribs, x_values, feature_names, n=5):
    """The n columns with the biggest push, as (name, value, push)."""
    order = np.argsort(-np.abs(contribs))[:n]
    return [(feature_names[i], float(x_values[i]), float(contribs[i])) for i in order]

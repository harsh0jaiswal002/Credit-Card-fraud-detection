"""
PART 1: Look at the data (EDA = Exploratory Data Analysis).
Run:  python src/01_eda.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import FIG_DIR, TARGET
from data_loader import load_data, basic_checks

FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_style("whitegrid")

df = load_data()
print("=== BASIC CHECKS ===")
basic_checks(df)

# 1. How unbalanced is the data?
fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(x=TARGET, data=df, ax=ax, hue=TARGET, palette=["#4C9F70", "#D64545"], legend=False)
ax.set_xticks([0, 1], ["Normal", "Fraud"])
ax.set_yscale("log")
ax.set_title("Class balance (log scale)")
ax.set_xlabel("")
fig.tight_layout(); fig.savefig(FIG_DIR / "01_class_balance.png", dpi=150); plt.close(fig)

# 2. Amount: normal vs fraud
fig, ax = plt.subplots(figsize=(6, 4))
for label, name, color in [(0, "Normal", "#4C9F70"), (1, "Fraud", "#D64545")]:
    ax.hist(np.log1p(df.loc[df[TARGET] == label, "Amount"]), bins=40,
            alpha=0.6, density=True, label=name, color=color)
ax.set_title("Transaction amount (log scale)")
ax.set_xlabel("log(1 + Amount)"); ax.set_ylabel("Share of transactions")
ax.legend()
fig.tight_layout(); fig.savefig(FIG_DIR / "02_amount.png", dpi=150); plt.close(fig)

# 3. Time: when do transactions happen?
fig, ax = plt.subplots(figsize=(6, 4))
hours = df["Time"] / 3600
ax.hist(hours[df[TARGET] == 0], bins=48, alpha=0.6, density=True, label="Normal", color="#4C9F70")
ax.hist(hours[df[TARGET] == 1], bins=48, alpha=0.6, density=True, label="Fraud", color="#D64545")
ax.set_title("Transactions over time")
ax.set_xlabel("Hours since first transaction"); ax.set_ylabel("Share of transactions")
ax.legend()
fig.tight_layout(); fig.savefig(FIG_DIR / "03_time.png", dpi=150); plt.close(fig)

# 4. Which V columns best separate fraud from normal?
corr = df.drop(columns=["Time"]).corr()[TARGET].drop(TARGET)
top = corr.abs().sort_values(ascending=False).head(10).index
fig, ax = plt.subplots(figsize=(6, 4))
colors = ["#D64545" if corr[c] > 0 else "#3B6FB6" for c in top]
ax.barh(top[::-1], corr[top][::-1], color=colors[::-1])
ax.set_title("Top 10 columns linked to fraud")
ax.set_xlabel("Correlation with fraud")
fig.tight_layout(); fig.savefig(FIG_DIR / "04_top_features.png", dpi=150); plt.close(fig)

# 5. Simple numbers for fraud vs normal amounts
print("\n=== AMOUNT SUMMARY ===")
print(df.groupby(TARGET)["Amount"].describe().round(2))
print("\nTop 10 columns linked to fraud:")
print(corr[top].round(3))
print("\nPictures saved in:", FIG_DIR)

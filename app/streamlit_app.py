"""
PART 8: The FraudShield web app.
Run from the project folder:   streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scoring as sc

SAMPLE = Path(__file__).resolve().parent / "sample_transactions.csv"

st.set_page_config(page_title="credit card fraud detection", layout="wide")
st.title(" credit card fraud detection")
st.caption("Credit card fraud detection with cost-based alerts and explanations. ")


@st.cache_resource
def get_artifacts():
    return sc.load_artifacts()


try:
    art = get_artifacts()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

# ---------------- sidebar ----------------
st.sidebar.header("Settings")
st.sidebar.write(f"**Chosen threshold:** {art.threshold:.2f}")
st.sidebar.write(f"**Cost to check one alert:** {art.alert_cost:g}")
threshold = st.sidebar.slider(
    "Alert threshold", 0.01, 0.99, float(art.threshold), 0.01,
    help="Lower = more alerts, more fraud caught, more false alarms.")
source = st.sidebar.radio("Data", ["Sample transactions", "Upload a CSV"])

# ---------------- load data ----------------
df_raw = None
if source == "Upload a CSV":
    up = st.file_uploader("Upload a CSV with columns Time, V1..V28, Amount (and optionally Class)", type="csv")
    if up is not None:
        df_raw = pd.read_csv(up)
else:
    if SAMPLE.exists():
        df_raw = pd.read_csv(SAMPLE)
    else:
        st.info("Sample file not found. Run  python src/08_prepare_app.py  first, or upload your own CSV.")

if df_raw is None:
    st.stop()

missing = sc.missing_columns(df_raw)
if missing:
    st.error("Your file is missing these columns: " + ", ".join(missing))
    st.stop()

df_raw = df_raw.reset_index(drop=True)
out, X = sc.score(df_raw, art, threshold)
out = sc.add_reason_text(out, X, df_raw, art)

tab1, tab2 = st.tabs(["All transactions", "One transaction"])

# ---------------- tab 1 ----------------
with tab1:
    n_alert = int(out["alert"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Transactions", f"{len(out):,}")
    c2.metric("Alerts raised", f"{n_alert:,}")
    c3.metric("Alert rate", f"{n_alert / len(out) * 100:.2f}%")

    summary = sc.money_summary(out, art)
    if summary:
        st.subheader("Results")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Frauds caught", summary["frauds_caught"])
        m2.metric("Frauds missed", summary["frauds_missed"])
        m3.metric("False alarms", summary["false_alarms"])
        m4.metric("Money saved vs no model", f"{summary['saved']:,.0f}")
        st.caption("Cost = Amount of missed frauds + cost of every alert. "
                   "The cost per alert is an assumption (see the notes).")

    st.subheader("Transactions, most suspicious first")
    show_cols = ["fraud_chance", "alert", "Amount", "reasons"] + (["Class"] if "Class" in out.columns else [])
    table = out[show_cols].sort_values("fraud_chance", ascending=False)
    table["fraud_chance"] = table["fraud_chance"].round(3)
    st.dataframe(table, use_container_width=True, height=400)
    st.download_button("Download results as CSV", out.to_csv(index=False).encode("utf-8"),
                       file_name="fraudshield_results.csv", mime="text/csv")

# ---------------- tab 2 ----------------
with tab2:
    order = out["fraud_chance"].sort_values(ascending=False).index.tolist()
    pos = st.selectbox("Pick a transaction (row number, most suspicious first)", order)
    row = out.loc[pos]
    a, b = st.columns(2)
    a.metric("Fraud chance", f"{row['fraud_chance'] * 100:.1f}%")
    b.metric("Decision", "ALERT: check this" if row["alert"] else "No alert")
    if "Class" in out.columns:
        st.write("normal or fraud :", "**FRAUD**" if row["Class"] == 1 else "**normal**")

    st.subheader("Why?")
    reasons = sc.reasons_for_row(art, X, df_raw, pos, n=6)
    labels = [f"{nm} = {val:.2f}" for nm, val, _ in reasons][::-1]
    pushes = [p for _, _, p in reasons][::-1]
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(labels, pushes, color=["#D64545" if p > 0 else "#3B6FB6" for p in pushes])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Red = pushes toward fraud, blue = pushes toward normal")
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("V1 to V28 are scrambled by the bank for privacy, so they cannot be translated "
               "into real-world reasons like the shop or country.")

    st.subheader("What if the amount or the time were different?")
    w1, w2 = st.columns(2)
    new_amount = w1.number_input("Amount", min_value=0.0, value=float(row["Amount"]), step=10.0)
    new_hour = w2.slider("Hour of day", 0.0, 24.0, float((row["Time"] / 3600) % 24), 0.5)
    chance, _, _ = sc.what_if(df_raw, pos, art, new_amount, new_hour)
    st.write(f"Fraud chance with these values: **{chance * 100:.1f}%** "
             f"({'alert' if chance >= threshold else 'no alert'})")

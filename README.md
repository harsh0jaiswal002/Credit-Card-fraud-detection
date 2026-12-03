# FraudShield

Cost-sensitive and explainable credit card fraud detection on highly imbalanced transaction data.

A machine learning pipeline that finds rare fraudulent card transactions, chooses its alert threshold from
business costs instead of the default 0.5, explains each alert, and ships as a small Streamlit app.

**Dataset:** [Credit Card Fraud Detection (ULB, Kaggle)](https://www.kaggle.com/mlg-ulb/creditcardfraud) -
284,807 transactions, 492 frauds (0.172%). Put `creditcard.csv` in `data/`.

## What it does
1. **Data prep** - remove duplicates, build `Amount_log` and `Hour`, split by time (60/20/20), scale using train only.
2. **Baselines** - Logistic Regression and Random Forest, judged with PR-AUC, not accuracy.
3. **Imbalance** - class weights vs undersampling vs SMOTE (SMOTE written from scratch in `src/resampling.py`).
4. **Better models** - XGBoost, and Isolation Forest for unlabeled anomaly detection.
5. **Cost-based threshold** - minimise (missed fraud amounts + cost per alert) on validation, then one final test.
6. **Explainability** - per-transaction and global explanations (SHAP for tree models, exact by-hand for linear).
7. **App** - upload transactions, get fraud chance, decision, reasons, and a what-if tool.

## Run it
```bash
pip install -r requirements.txt
python src/01_eda.py
python src/02_prepare_data.py
python src/03_baseline_models.py
python src/04_imbalance.py
python src/05_better_models.py
python src/06_cost_threshold.py     # uses the test set - run once for final numbers
python src/07_explain.py
python src/08_prepare_app.py
streamlit run app/streamlit_app.py
```
`src/make_fake_data.py` only makes fake data to test the code. Never use it for results.

## Results
Fill these in from your own run (see `reports/`):

| Item | Value |
|---|---|
| Final model | |
| Validation PR-AUC | |
| Test PR-AUC | |
| Chosen threshold | |
| Test: frauds caught / missed / false alarms | |
| Estimated money saved vs no model | |
| Speed per transaction (ms) | |

## Limitations
- Features V1-V28 are anonymised (PCA), so explanations name columns, not real-world reasons.
- Only 2 days of data and a few hundred frauds: scores are noisy and drift cannot be tested.
- The alert cost (`ALERT_COST` in `src/config.py`) is an assumption, not bank data.
- The app is a prototype: no authentication, no live data, no retraining.

## Project layout
```
data/      raw and processed data (not committed)
src/       numbered scripts, one per part
app/       Streamlit app (scoring.py = logic, streamlit_app.py = screen)
models/    saved models and settings (not committed)
reports/   result tables and figures
```

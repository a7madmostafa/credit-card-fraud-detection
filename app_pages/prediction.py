"""
prediction.py - use the best model from the app.

Two ways:
1. Random transaction -> pick one from the test sample and see what the model says
2. Upload a CSV       -> predict many transactions and download the result

We reuse get_model() (champion.py) and predict_fraud() (src/predict.py) -> no new prediction code.
"""

import pandas as pd
import streamlit as st

from config import SAMPLE_PATH, TARGET, DROP_COLUMNS
from predict import predict_fraud
from app_pages.champion import get_model

# The columns the model needs: V1...V28 + Amount, without DROP_COLUMNS (V13, V15, ...)
FEATURES = [col for col in [f"V{i}" for i in range(1, 29)] + ["Amount"] if col not in DROP_COLUMNS]


# Not test.csv: it is not in Git (too big) -> evaluate.py saves a small sample of it (in Git)
@st.cache_data
def load_test_data():
    return pd.read_csv(SAMPLE_PATH)


st.title("🔎 Predict fraud")

best = get_model()

# No model yet? -> show a message instead of an error
if best is None:
    st.warning("No trained model yet. Run `uv run main.py` first, then refresh this page.")
    st.stop()

# No sample yet? -> same idea
if not SAMPLE_PATH.exists():
    st.warning("No test sample yet. Run `uv run src/evaluate.py` first, then refresh this page.")
    st.stop()

test = load_test_data()
st.write(f"Model: **{best['model_name']}** (version {best['version']}) | threshold: **{best['threshold']:.3f}** "
         "→ fraud if the probability is above the threshold")

# st.tabs -> 2 tabs on the same page
tab_random, tab_upload = st.tabs(["🎲 Random transaction", "📁 Upload a CSV"])

# ---------- Tab 1: random transaction ----------
with tab_random:
    st.write("Pick a transaction from a sample of the **test set** (the model never saw it).")
    only_frauds = st.checkbox("Pick only from real frauds")

    # st.button -> True only on the click
    if st.button("Pick a random transaction"):
        pool = test[test[TARGET] == 1] if only_frauds else test
        transaction = pool.sample(1)
        result = predict_fraud(best, transaction).iloc[0]

        col1, col2, col3 = st.columns(3)
        col1.metric("Fraud probability", f"{result['fraud_probability']:.1%}")
        col2.metric("Model says", "Fraud" if result["is_fraud"] == 1 else "Normal")
        col3.metric("Real answer", "Fraud" if result[TARGET] == 1 else "Normal")

        if result["is_fraud"] == result[TARGET]:
            st.success("The model is right ✅")
        else:
            st.error("The model is wrong ❌")

        st.write("The transaction:")
        st.dataframe(transaction, hide_index=True)

# ---------- Tab 2: upload a CSV ----------
with tab_upload:
    st.write(f"Upload a CSV with these {len(FEATURES)} columns: {', '.join(FEATURES)}")

    # A small file to try the upload with
    sample = test.drop(columns=[TARGET]).sample(200, random_state=1)
    st.download_button("Download a sample file to try", sample.to_csv(index=False),
                       file_name="sample_transactions.csv")

    uploaded = st.file_uploader("Your CSV file", type="csv")
    if uploaded is not None:
        transactions = pd.read_csv(uploaded)

        missing = [col for col in FEATURES if col not in transactions.columns]
        if missing:
            st.error(f"These columns are missing: {missing}")
        else:
            result = predict_fraud(best, transactions)

            col1, col2 = st.columns(2)
            col1.metric("Transactions", f"{len(result):,}")
            col2.metric("Flagged as fraud", f"{result['is_fraud'].sum():,}")

            st.write("Most suspicious first:")
            result = result.sort_values("fraud_probability", ascending=False)
            st.dataframe(result, hide_index=True)

            st.download_button("Download the predictions", result.to_csv(index=False),
                               file_name="predictions.csv")

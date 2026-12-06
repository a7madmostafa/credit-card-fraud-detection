"""
home.py - the first page: what the project is and how good the model is.
The model comes from models/champion/ (a copy of @champion), the numbers from reports/.
"""

import pandas as pd
import streamlit as st

from config import REPORTS_DIR
from app_pages.champion import get_model


st.title("💳 Credit Card Fraud Detection")
st.write("An **educational** machine learning project: from the raw data to a web app, step by step.")

# ---------- The data ----------
st.header("📊 The data")
st.markdown("""
- [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 284,807 card transactions in 2 days (September 2013, Europe)
- Only **492 frauds** (0.17%) → very imbalanced
- Features: `V1`...`V28` (hidden, PCA), `Amount`, `Time`
""")

# ---------- The best model ----------
st.header("🏆 The best model")

best = get_model()

# No model yet? (e.g. just cloned the repo) -> show a message instead of an error
if best is None:
    st.warning("No trained model yet. Run `uv run main.py` first, then refresh this page.")
    st.stop()   # stop the page here

test_metrics = pd.read_csv(REPORTS_DIR / "test_metrics.csv").iloc[0]

st.write(f"Model: **{best['model_name']}** (version {best['version']}) | threshold: **{best['threshold']:.3f}**")

# st.columns -> put things side by side
col1, col2, col3 = st.columns(3)
col1.metric("Precision", f"{test_metrics['test_precision']:.1%}", help="Of our alerts, how many are real frauds")
col2.metric("Recall", f"{test_metrics['test_recall']:.1%}", help="Of all real frauds, how many we caught")
col3.metric("PR-AUC", f"{test_metrics['test_pr_auc']:.3f}", help="Precision and recall together")

st.caption("Scores on the test set (56,746 transactions the model never saw).")

col_left, col_right = st.columns(2)
with col_left:
    st.subheader("All models (CV PR-AUC)")
    comparison = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    st.dataframe(comparison, hide_index=True)
with col_right:
    st.subheader("Confusion matrix")
    st.image(str(REPORTS_DIR / "confusion_matrix.png"))

# ---------- How to use the app ----------
st.header("🧭 How to use the app")
st.markdown("""
- **Home** → this page
- **Explore the data** → the main charts of the EDA
- **Predict fraud** → try the model on a random transaction or upload your own CSV
""")

"""
eda.py - explore the data in the browser (the main charts of notebooks/01_eda.ipynb).
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from config import RAW_DATA_PATH


# @st.cache_data -> load the file only ONCE.
# Without it, every click runs the page again -> reads 150 MB again (slow).
@st.cache_data
def load_data():
    """Read the raw data and add an Hour column."""
    df = pd.read_csv(RAW_DATA_PATH)
    df["Hour"] = (df["Time"] // 3600) % 24
    return df


st.title("📊 Explore the data")

# No data yet? -> show a message instead of an error
if not RAW_DATA_PATH.exists():
    st.warning("Data not found. Download `creditcard.csv` from Kaggle and put it in `data/raw/`.")
    st.stop()

df = load_data()

# ---------- Overview ----------
st.header("Overview")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Transactions", f"{len(df):,}")
col2.metric("Frauds", f"{df['Class'].sum():,}")
col3.metric("Fraud %", f"{df['Class'].mean():.3%}")
col4.metric("Duplicated rows", f"{df.duplicated().sum():,}")

# ---------- Class balance ----------
st.header("Normal vs Fraud")
fig, ax = plt.subplots(figsize=(6, 3))
df["Class"].value_counts().plot(kind="bar", color=["steelblue", "crimson"], ax=ax)
ax.set_xticklabels(["Normal (0)", "Fraud (1)"], rotation=0)
ax.set_ylabel("Count")
st.pyplot(fig)
st.markdown("- Only 0.17% are frauds → accuracy is useless, we use **precision, recall, PR-AUC**")

# ---------- Amount ----------
st.header("Amount")
col_left, col_right = st.columns(2)
with col_left:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.boxplot(data=df, x="Class", y="Amount", ax=ax)
    ax.set_yscale("log")
    ax.set_title("Amount by class (log scale)")
    st.pyplot(fig)
with col_right:
    st.dataframe(df.groupby("Class")["Amount"].describe().round(2))
    st.markdown("""
- Frauds are usually **small** (median 9.25 vs 22.00)
- Many frauds are ≤ 1 → maybe testing a stolen card
""")

# ---------- Time ----------
st.header("Transactions per hour")
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
df[df["Class"] == 0]["Hour"].plot(kind="hist", bins=24, ax=axes[0], color="steelblue")
axes[0].set_title("Normal")
df[df["Class"] == 1]["Hour"].plot(kind="hist", bins=24, ax=axes[1], color="crimson")
axes[1].set_title("Fraud")
st.pyplot(fig)
st.markdown("""
- `Hour` = hours since the first transaction (not the real clock)
- Normal transactions drop in hours 1-7, frauds don't
- But `Time` did not help the model → we dropped it
""")

# ---------- V features ----------
st.header("V features: normal vs fraud")
st.write("Choose a feature to compare its values for normal and fraud transactions.")

# st.selectbox -> a drop-down list; the page runs again with the new choice
feature = st.selectbox("Feature", [f"V{i}" for i in range(1, 29)], index=13)  # index 13 -> V14

fig, ax = plt.subplots(figsize=(8, 3.5))
# density=True -> compare the SHAPES (frauds are only 492, normal are 284,315)
df[df["Class"] == 0][feature].plot(kind="hist", bins=60, density=True, alpha=0.5, label="Normal", ax=ax)
df[df["Class"] == 1][feature].plot(kind="hist", bins=60, density=True, alpha=0.5, label="Fraud", color="crimson", ax=ax)
ax.set_xlabel(feature)
ax.legend()
st.pyplot(fig)
st.markdown("- Try **V3, V14, V17, V12, V10** → very different for fraud. Try **V13, V15, V22** → almost the same → we dropped them.")

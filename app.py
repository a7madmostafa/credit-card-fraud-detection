"""
app.py - the entry point of the Streamlit app.

It does 2 things:
1. Page settings (title, icon, layout)
2. The menu of pages (navigation) -> each page is a file in app_pages/

How to run it:
    uv run streamlit run app.py
"""

import sys

import streamlit as st

# Our scripts (config.py, predict.py) are in the src/ folder.
# Add src/ to the places Python looks for imports -> the pages can do "from config import ..."
sys.path.append("src")

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")

# The menu: the first page in the list is the default page
page = st.navigation([
    st.Page("app_pages/home.py", title="Home", icon="🏠"),
    st.Page("app_pages/eda.py", title="Explore the data", icon="📊"),
    st.Page("app_pages/prediction.py", title="Predict fraud", icon="🔎"),
])
page.run()

"""ML Playground entry point."""
import streamlit as st

st.set_page_config(page_title="ML Playground", layout="wide")
pg = st.navigation([
    st.Page("app_pages/home.py", title="Home", default=True),
    st.Page("app_pages/supervised_page.py", title="Supervised"),
    st.Page("app_pages/unsupervised_page.py", title="Unsupervised"),
    st.Page("app_pages/compare_page.py", title="Compare models"),
])
pg.run()

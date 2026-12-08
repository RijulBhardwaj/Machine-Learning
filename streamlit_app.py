"""ML Playground entry point."""
import streamlit as st

st.set_page_config(page_title="ML Playground", layout="wide")
pg = st.navigation([
    st.Page("app_pages/home.py", title="Home", default=True),
    st.Page("app_pages/supervised_page.py", title="Supervised"),
    st.Page("app_pages/unsupervised_page.py", title="Unsupervised"),
    st.Page("app_pages/compare_page.py", title="Compare models"),
    st.Page("app_pages/steps_page.py", title="Step-through"),
    st.Page("app_pages/lab_page.py", title="Bias-variance lab"),
    st.Page("app_pages/search_page.py", title="Hyperparameter search"),
    st.Page("app_pages/explain_page.py", title="Explain model"),
    st.Page("app_pages/decomp_page.py", title="PCA / LDA"),
])
pg.run()

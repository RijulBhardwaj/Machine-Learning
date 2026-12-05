import pandas as pd
import streamlit as st

from mlplay import datasets
from mlplay import supervised as sup

st.title("Compare models")
task = st.sidebar.radio("Task", ["classification", "regression"])
ds = st.sidebar.selectbox("Dataset", datasets.CLASSIFICATION if task == "classification" else datasets.REGRESSION)
folds = st.sidebar.slider("CV folds", 3, 10, 5)
X, y, _, _ = datasets.load(ds)
st.caption(f"{ds}: {X.shape[0]} samples. Every model uses default hyperparameters; scores are mean and std over {folds}-fold cross-validation.")
st.dataframe(pd.DataFrame(sup.compare_models(X, y, task, folds=folds)), hide_index=True)

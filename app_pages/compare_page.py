import pandas as pd
import streamlit as st

from mlplay import datasets, quiz
from mlplay import supervised as sup

st.title("Compare models")
task = st.sidebar.radio("Task", ["classification", "regression"])
ds = st.sidebar.selectbox("Dataset", datasets.CLASSIFICATION if task == "classification" else datasets.REGRESSION)
folds = st.sidebar.slider("CV folds", 3, 10, 5)
X, y, _, _ = datasets.load(ds)
st.caption(f"{ds}: {X.shape[0]} samples. Every model uses default hyperparameters; scores are mean and std over {folds}-fold cross-validation.")
st.dataframe(pd.DataFrame(sup.compare_models(X, y, task, folds=folds)), hide_index=True)
quiz.checkpoint("compare_page", [('Two models score 0.95 and 0.94 with fold std 0.03. Is the first clearly better?', ['Yes', 'No, the difference is within fold noise'], 1, 'Differences smaller than the std are not reliable.'), ('Why use cross-validation instead of one split?', ['It averages over several splits, reducing luck', 'It is cheaper'], 0, 'Each sample is used for validation exactly once.')])

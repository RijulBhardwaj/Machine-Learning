import pandas as pd
import streamlit as st

from mlplay import datasets, lab, plots, quiz
from mlplay import supervised as sup

st.title("Explain this model")
task = st.sidebar.radio("Task", ["classification", "regression"])
ds = st.sidebar.selectbox("Dataset", datasets.CLASSIFICATION if task == "classification" else datasets.REGRESSION)
model_name = st.sidebar.selectbox("Model", sup.CLASSIFIERS if task == "classification" else sup.REGRESSORS)
X, y, feats, cnames = datasets.load(ds)
defaults = {k: v[1] for k, v in sup.HYPERPARAMS.get(model_name, {}).items()}
rows, model, Xte = lab.explain(sup.build_model(model_name, task, **defaults), X, y, feats, task)
st.caption("Permutation importance: how much the held-out score drops when one feature is shuffled "
           "(10 repeats, 75/25 split, seed 0). Correlated features can share importance, and a poor model gives "
           "meaningless importances.")
st.pyplot(plots.importance_fig(rows))
st.dataframe(pd.DataFrame(rows).round(4), hide_index=True)
feat = st.selectbox("Partial dependence for feature", feats, index=feats.index(rows[0]["feature"]))
cls = 0
if task == "classification":
    cls = st.selectbox("Class", range(len(cnames)), format_func=lambda i: cnames[i])
g, avg = lab.pdp(model, X, feats.index(feat), task, target_class=cls)
st.pyplot(plots.pdp_fig(g, avg, feat, "P(class)" if task == "classification" else "prediction"))
quiz.checkpoint("explain_page", [('A feature with importance near 0 means...', ['It is useless in the world', "Shuffling it barely hurts this model's held-out score"], 1, 'Importance is model-specific and can be shared by correlated features.'), ('Partial dependence shows...', ['Average prediction as one feature varies', 'The true causal effect'], 0, 'It is a model summary, not a causal claim.')])

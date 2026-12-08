import numpy as np
import pandas as pd
import streamlit as st

from mlplay import datasets, plots, quiz
from mlplay import supervised as sup

st.title("Supervised learning")
task = st.sidebar.radio("Task", ["classification", "regression"])
dsname = st.sidebar.selectbox("Dataset", datasets.CLASSIFICATION if task == "classification" else datasets.REGRESSION)
upload = st.sidebar.file_uploader("...or upload your own CSV", type="csv")
noise = st.sidebar.slider("Noise (synthetic sets)", 0.0, 1.0, 0.25, 0.05)
test_size = st.sidebar.slider("Test fraction", 0.1, 0.5, 0.25, 0.05)
model_name = st.sidebar.selectbox("Model", sup.CLASSIFIERS if task == "classification" else sup.REGRESSORS)

params = {}
for k, spec in sup.HYPERPARAMS.get(model_name, {}).items():
    kind, default = spec[0], spec[1]
    if kind == "int":
        params[k] = st.sidebar.slider(k, spec[2], spec[3], default)
    elif kind == "log":
        params[k] = float(np.exp(st.sidebar.slider(f"log {k}", float(np.log(spec[2])), float(np.log(spec[3])),
                                                   float(np.log(default)))))
        st.sidebar.caption(f"{k} = {params[k]:.4g}")
    else:
        params[k] = st.sidebar.selectbox(k, spec[2], index=spec[2].index(default))
if model_name == "Decision Tree" and task == "regression":
    params["max_depth"] = st.sidebar.slider("max_depth", 1, 15, 3)

X, y, feats, cnames = datasets.load(dsname, noise=noise)
if upload is not None:
    df = pd.read_csv(upload)
    target = st.sidebar.selectbox("Target column", list(df.columns), index=len(df.columns) - 1)
    try:
        X, y, feats, cnames = datasets.from_csv(df, target, task)
        dsname = f"uploaded CSV ({upload.name})"
    except ValueError as e:
        st.sidebar.error(f"Upload not usable ({e}); showing the built-in dataset.")
st.caption(f"{dsname}: {X.shape[0]} samples, {X.shape[1]} features. Metrics below are on a "
           f"{int((1 - test_size) * 100)}/{int(test_size * 100)} hold-out split (seed 0).")
res = sup.evaluate(sup.build_model(model_name, task, **params), X, y, task, test_size=test_size)

c1, c2 = st.columns(2)
c1.subheader("Train metrics"); c1.table(pd.DataFrame(res["train"], index=[f"n={res['n_train']}"]).round(4))
c2.subheader("Test metrics"); c2.table(pd.DataFrame(res["test"], index=[f"n={res['n_test']}"]).round(4))

a, b = st.columns(2)
with a:
    if task == "classification":
        names = cnames or [str(c) for c in np.unique(y)]
        st.pyplot(plots.confusion_fig(res["confusion"], names))
    else:
        st.pyplot(plots.residual_fig(res["yte"], res["pred_test"]))
with b:
    if task == "classification":
        bd = sup.decision_boundary(model_name, params, X, y)
        st.pyplot(plots.boundary_fig(*bd, class_names=cnames))
        if bd[5]:
            st.caption("More than 2 features: data standardised and projected with PCA; the model is refit on the 2 components "
                       "(its accuracy differs from the full-feature metrics above).")
    else:
        sizes, tr, va = sup.learning_curve_data(sup.build_model(model_name, task, **params), X, y, task)
        st.pyplot(plots.learning_curve_fig(sizes, tr, va, "R2"))
if task == "classification":
    sizes, tr, va = sup.learning_curve_data(sup.build_model(model_name, task, **params), X, y, task)
    st.pyplot(plots.learning_curve_fig(sizes, tr, va, "accuracy"))
quiz.checkpoint("supervised_page", [('Test accuracy is far below train accuracy. What should you try?', ['Increase model complexity', 'Simplify the model or add data'], 1, 'That gap signals overfitting; simpler models or more data narrow it.'), ('Why do we report metrics on a held-out test split?', ['It is faster', 'Train metrics are optimistic about unseen data'], 1, 'A model has already seen its training rows.'), ('In the learning curve, train and validation scores both plateau low. More data will...', ['Probably not help much', 'Fix everything'], 0, 'Low plateaus mean high bias; the model needs more capacity or features.')])

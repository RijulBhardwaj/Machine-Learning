import numpy as np
import streamlit as st

from mlplay import datasets, lab, plots, quiz

st.title("Bias-variance and overfitting lab")
task = st.sidebar.radio("Task", ["regression", "classification"])
models = [m for (t, m) in lab.SWEEPS if t == task]
model = st.sidebar.selectbox("Model", models)
ds = st.sidebar.selectbox("Dataset", ["sine_small", "synthetic_curve", "diabetes"] if task == "regression" else
                          ["moons", "breast_cancer", "iris"])
noise = st.sidebar.slider("Noise (synthetic)", 0.0, 1.0, 0.6, 0.05)
X, y, _, _ = datasets.load(ds, noise=noise)
param, values, tr, va = lab.complexity_curve(model, task, X, y)
metric = "accuracy" if task == "classification" else "R2"
st.pyplot(plots.complexity_fig(param, values, tr, va, metric))
best = int(np.argmax(va.mean(1)))
chosen = st.select_slider(f"Pick {param}", values, value=values[best])
i = values.index(chosen)
c1, c2, c3 = st.columns(3)
c1.metric(f"Train {metric}", f"{tr[i].mean():.3f}")
c2.metric(f"CV {metric}", f"{va[i].mean():.3f}")
gap = tr[i].mean() - va[i].mean()
c3.metric("Gap (train - CV)", f"{gap:.3f}")
st.info("Large gap with high train score: overfitting (high variance). Both scores low: underfitting (high bias). "
        f"Best CV {param} here: {values[best]}. Scores are 5-fold CV means on {len(y)} samples; the shaded band is +-1 std.")
quiz.checkpoint("lab", [
    ("A model scores 0.99 on train but 0.70 in cross-validation. What is happening?",
     ["Underfitting", "Overfitting", "Good fit"], 1, "A big train/CV gap means the model memorised noise."),
    ("Both train and CV scores are low and close together. What is it?",
     ["Overfitting", "Underfitting (high bias)", "Data leakage"], 1,
     "The model is too simple to capture the pattern."),
    ("Which choice of complexity should you pick?",
     ["Highest train score", "Highest CV score"], 1, "CV score estimates performance on unseen data."),
])

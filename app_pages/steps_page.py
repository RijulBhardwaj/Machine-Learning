import streamlit as st

from mlplay import datasets, plots, quiz, steps

st.title("Step through the algorithms")
st.caption("Drag the slider to replay each iteration of the from-scratch implementations.")
algo = st.sidebar.radio("Algorithm", ["Gradient descent (linear regression)", "K-Means", "Gaussian mixture (EM)"])

if algo.startswith("Gradient"):
    lr = st.sidebar.slider("learning rate", 0.01, 1.5, 0.1, 0.01)
    X, y, _, _ = datasets.load("synthetic_curve", noise=0.1)
    info = steps.gd_path(X[:, 0], y, lr=lr, n_steps=60)
    t = st.slider("Step", 0, 60, 0)
    c1, c2 = st.columns(2)
    c1.pyplot(plots.gd_fig(info, t))
    c2.metric("Loss", f"{info['loss'][t]:.4f}", delta=None if t == 0 else f"{info['loss'][t] - info['loss'][t - 1]:+.4f}",
              delta_color="inverse")
    c2.write("Each step moves (w, b) downhill: new = old - lr x gradient. Raise the learning rate past about 1.2 "
             "to watch it overshoot and diverge; lower it to see slow progress.")
else:
    ds = st.sidebar.selectbox("Dataset", ["blobs", "moons"])
    k = st.sidebar.slider("k", 2, 6, 3)
    X, y, _, _ = datasets.load(ds)
    if algo == "K-Means":
        hist = steps.kmeans_steps(X, k, seed=st.sidebar.number_input("seed", 0, 99, 0))
        t = st.slider("Iteration", 0, len(hist) - 1, 0) if len(hist) > 1 else 0
        st.pyplot(plots.kmeans_step_fig(X, hist[t]))
        st.caption(f"Converged after {len(hist) - 1} iterations. Each iteration assigns points to the nearest centroid, "
                   "then moves each centroid to the mean of its points.")
    else:
        hist = steps.gmm_steps(X, k, n_steps=15)
        t = st.slider("EM step", 1, len(hist), 1)
        st.pyplot(plots.gmm_step_fig(X, hist[t - 1]))
        st.caption("E-step: compute each point's responsibility for each Gaussian. M-step: refit means, covariances and "
                   "weights. The log-likelihood never decreases.")
quiz.checkpoint("steps_page", [('In k-means, inertia across iterations...', ['Never increases', 'Can go up and down'], 0, 'Both assignment and update steps reduce or keep inertia.'), ('Gradient descent with a very large learning rate usually...', ['Converges faster', 'Overshoots and may diverge'], 1, 'Steps jump over the minimum.'), ('The EM log-likelihood...', ['Never decreases', 'Oscillates randomly'], 0, 'EM is a monotone ascent on the likelihood.')])

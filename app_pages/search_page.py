import streamlit as st

from mlplay import datasets, plots, quiz, search

st.title("Hyperparameter search: grid vs random")
ds = st.sidebar.selectbox("Dataset", ["moons", "breast_cancer", "wine"])
budget = st.sidebar.slider("Evaluation budget", 4, 36, 16)
seed = st.sidebar.number_input("Random-search seed", 0, 99, 0)
X, y, _, _ = datasets.load(ds, noise=0.35)
cs, gs, Z = search.heatmap(X, y, res=10)
grid = search.run_search(X, y, search.grid_points(budget))
rand = search.run_search(X, y, search.random_points(len(grid["points"]), seed=int(seed)))
st.pyplot(plots.search_fig(cs, gs, Z, grid, rand))
c1, c2, c3 = st.columns(3)
c1.metric("Grid best", f"{max(grid['scores']):.3f}", f"{len(grid['points'])} evals", delta_color="off")
c2.metric("Random best", f"{max(rand['scores']):.3f}", f"{len(rand['points'])} evals", delta_color="off")
c3.metric("Surface max (10x10)", f"{Z.max():.3f}")
st.caption("RBF SVM, C in 1e-2..1e3 and gamma in 1e-4..1e1 (log scale), 5-fold CV accuracy on "
           f"{len(y)} samples. Both searches get the same number of evaluations; change the seed to see random "
           "search's luck vary.")
quiz.checkpoint("search", [
    ("Why can random search beat grid search with the same budget?",
     ["It tries more distinct values of each parameter", "It uses a better model", "It avoids cross-validation"],
     0, "A grid repeats the same few values per axis; random points test a new value on every axis each time."),
    ("Is the best CV score a fair estimate of future accuracy?",
     ["Yes", "No, it is optimistically biased by the search"], 1,
     "Picking the max over many tries leaks into the estimate; confirm on a separate test set."),
])

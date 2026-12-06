import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler

from mlplay import datasets, plots, quiz
from mlplay import unsupervised as uns

st.title("Unsupervised learning")
ds = st.sidebar.selectbox("Dataset", datasets.CLUSTERING)
algo = st.sidebar.selectbox("Algorithm", uns.ALGORITHMS)
noise = st.sidebar.slider("Noise (synthetic sets)", 0.0, 1.0, 0.25, 0.05)
k = st.sidebar.slider("k (clusters)", 2, 8, 3)
eps = st.sidebar.slider("DBSCAN eps", 0.1, 3.0, 0.5, 0.05) if algo == "DBSCAN" else 0.5
min_samples = st.sidebar.slider("DBSCAN min_samples", 2, 20, 5) if algo == "DBSCAN" else 5

X, y, feats, _ = datasets.load(ds, noise=noise)

Xs = StandardScaler().fit_transform(X)
labels = uns.fit_cluster(algo, Xs, k=k, eps=eps, min_samples=min_samples)
X2, evr = uns.project_2d(X)
n_clusters = len(set(labels) - {-1})
sil = uns.silhouette(Xs, labels)
st.caption(f"{ds}: {X.shape[0]} samples, {X.shape[1]} features (standardised before clustering). "
           "Ground-truth labels are never used for fitting; ARI only compares afterwards.")
m1, m2, m3 = st.columns(3)
m1.metric("Clusters found", n_clusters)
m2.metric("Silhouette (all samples)", "n/a" if sil is None else f"{sil:.3f}")
m3.metric("Adjusted Rand vs true labels", f"{uns.ari(y, labels):.3f}")

a, b = st.columns(2)
a.pyplot(plots.cluster_fig(X2, labels, evr, f"{algo}"))
with b:
    st.pyplot(plots.pca_fig(uns.pca_variance(X))) if X.shape[1] > 2 else st.info("PCA variance needs more than 2 features.")
st.subheader("Choosing k (K-Means sweep)")
rows = uns.k_sweep(Xs, range(2, 9))
st.pyplot(plots.sweep_fig(rows))
st.dataframe(pd.DataFrame(rows).round(4), hide_index=True)
quiz.checkpoint("unsupervised_page", [('Silhouette near 0 means...', ['Clusters overlap or k is wrong', 'Perfect clustering'], 0, 'Near 0 means points sit between clusters.'), ('Why is ARI computed only after fitting?', ['Labels are not used for fitting, only for judging', 'It speeds up fitting'], 0, 'Clustering is unsupervised; true labels only serve as an external check.'), ('Which algorithm can mark points as noise?', ['K-Means', 'DBSCAN', 'Ward'], 1, 'DBSCAN labels low-density points -1.')])

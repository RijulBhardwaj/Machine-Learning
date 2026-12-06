"""Clustering and PCA helpers."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .scratch import gmm_em, kmeans

ALGORITHMS = ["K-Means", "K-Means (scratch)", "Gaussian Mixture", "Gaussian Mixture (scratch EM)",
              "Agglomerative (Ward)", "DBSCAN"]


def fit_cluster(name: str, X, k: int = 3, eps: float = 0.5, min_samples: int = 5, seed: int = 0):
    """Fit and return labels (DBSCAN noise = -1)."""
    if name == "K-Means":
        return KMeans(k, n_init=10, random_state=seed).fit_predict(X)
    if name == "K-Means (scratch)":
        return kmeans(X, k, seed=seed)[0]
    if name == "Gaussian Mixture":
        return GaussianMixture(k, covariance_type="full", random_state=seed, n_init=3).fit_predict(X)
    if name == "Gaussian Mixture (scratch EM)":
        return gmm_em(X, k, seed=seed)["labels"]
    if name == "Agglomerative (Ward)":
        return AgglomerativeClustering(k).fit_predict(X)
    if name == "DBSCAN":
        return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    raise ValueError(name)


def silhouette(X, labels):
    """Silhouette over non-noise points; None if fewer than 2 clusters."""
    mask = labels != -1
    if len(set(labels[mask])) < 2 or mask.sum() <= len(set(labels[mask])):
        return None
    return float(silhouette_score(X[mask], labels[mask]))


def k_sweep(X, ks, seed: int = 0):
    """Inertia (elbow) and silhouette for k-means over a range of k."""
    rows = []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=seed).fit(X)
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette": silhouette(X, km.labels_)})
    return rows


def pca_variance(X, seed: int = 0):
    """Explained variance ratio of all components (features standardised)."""
    p = PCA(random_state=seed).fit(StandardScaler().fit_transform(X))
    return p.explained_variance_ratio_


def project_2d(X, seed: int = 0):
    """Return (X2, explained_variance_ratio[:2] or None). Standardises when projecting."""
    if X.shape[1] <= 2:
        return np.asarray(X, float), None
    p = PCA(2, random_state=seed)
    return p.fit_transform(StandardScaler().fit_transform(X)), p.explained_variance_ratio_


def ari(y_true, labels):
    return float(adjusted_rand_score(y_true, labels))

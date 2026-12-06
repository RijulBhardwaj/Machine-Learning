"""PCA and LDA implemented from scratch with NumPy (validated against scikit-learn in tests)."""
from __future__ import annotations

import numpy as np


class PCAScratch:
    """PCA via SVD of the centred data matrix."""

    def __init__(self, n_components: int = 2):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = X.mean(0)
        _, s, vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        var = s**2 / (len(X) - 1)
        self.components_ = vt[: self.n_components]
        self.explained_variance_ = var[: self.n_components]
        self.explained_variance_ratio_ = var[: self.n_components] / var.sum()
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        return np.asarray(Z, float) @ self.components_ + self.mean_


class LDAScratch:
    """Fisher linear discriminant analysis (eigen-decomposition of Sw^-1 Sb).

    A tiny ridge on the within-class scatter keeps it solvable with collinear features.
    """

    def __init__(self, n_components: int = 2, reg: float = 1e-6):
        self.n_components = n_components
        self.reg = reg

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        classes = np.unique(y)
        d = X.shape[1]
        self.mean_ = X.mean(0)
        Sw, Sb = np.zeros((d, d)), np.zeros((d, d))
        for c in classes:
            Xc = X[y == c]
            mc = Xc.mean(0)
            Sw += (Xc - mc).T @ (Xc - mc)
            diff = (mc - self.mean_)[:, None]
            Sb += len(Xc) * diff @ diff.T
        Sw += self.reg * np.trace(Sw) / d * np.eye(d)
        vals, vecs = np.linalg.eig(np.linalg.solve(Sw, Sb))
        order = np.argsort(-vals.real)
        k = min(self.n_components, len(classes) - 1, d)
        self.scalings_ = vecs.real[:, order[:k]]
        self.eigenvalues_ = vals.real[order[:k]]
        tot = vals.real.clip(0).sum()
        self.explained_variance_ratio_ = self.eigenvalues_.clip(0) / tot if tot > 0 else self.eigenvalues_
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) @ self.scalings_

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)

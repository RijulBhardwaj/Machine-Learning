"""From-scratch NumPy implementations (kept from the original scripts, bugs fixed).

Each is validated against scikit-learn in tests/test_scratch.py.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class LinearRegressionGD(BaseEstimator, RegressorMixin):
    """Multivariate linear regression by batch gradient descent.

    Original bug: the script ran 1000 steps at alpha=0.01 on unscaled targets, so the
    polynomial version never converged. X and y are now standardised internally and
    the solution is mapped back to the original units.
    """

    def __init__(self, lr: float = 0.1, n_iter: int = 2000):
        self.lr = lr
        self.n_iter = n_iter

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        self.ymu_, self.ysd_ = y.mean(), (y.std() or 1.0)
        Z = (X - self.mu_) / self.sd_
        t = (y - self.ymu_) / self.ysd_
        m = len(t)
        w, b = np.zeros(Z.shape[1]), 0.0
        # Gradient descent diverges if lr > 1/lambda_max(Z'Z/m); cap it so it cannot blow up.
        lam = np.linalg.eigvalsh(Z.T @ Z / m).max() if Z.shape[1] else 1.0
        self.lr_used_ = min(self.lr, 1.0 / max(lam, 1e-12))
        self.cost_history_ = []
        for _ in range(self.n_iter):
            err = Z @ w + b - t
            w -= self.lr_used_ * (Z.T @ err) / m
            b -= self.lr_used_ * err.mean()
            self.cost_history_.append(float((err**2).sum() / (2 * m)))
        self.coef_ = w * self.ysd_ / self.sd_
        self.intercept_ = self.ymu_ + self.ysd_ * b - float(self.coef_ @ self.mu_)
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


class RidgeClosedForm(BaseEstimator, RegressorMixin):
    """Ridge via the normal equation, intercept unpenalised.

    Minimises ||y - Xw - b||^2 + alpha ||w||^2 (same objective as sklearn's Ridge).
    Uses solve() instead of the original explicit inverse.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        A = np.c_[np.ones(len(X)), X]
        reg = self.alpha * np.eye(A.shape[1])
        reg[0, 0] = 0.0
        theta = np.linalg.solve(A.T @ A + reg, A.T @ y)
        self.intercept_, self.coef_ = theta[0], theta[1:]
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


def kmeans(X, k: int, max_iter: int = 100, seed: int = 0, n_init: int = 5):
    """Lloyd's k-means with k-means++ seeding, best of n_init runs.

    Original bugs: centroids were the first k points, empty clusters were silently
    dropped (changing k), and convergence compared Python lists.
    Returns (labels, centroids, inertia).
    """
    X = np.asarray(X, float)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        C = _kmeanspp(X, k, rng)
        for _ in range(max_iter):
            d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
            labels = d.argmin(1)
            newC = C.copy()
            for j in range(k):
                pts = X[labels == j]
                if len(pts):
                    newC[j] = pts.mean(0)
                else:  # re-seed an empty cluster at the farthest point
                    newC[j] = X[d.min(1).argmax()]
            if np.allclose(newC, C):
                C = newC
                break
            C = newC
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        labels = d.argmin(1)
        inertia = float(d.min(1).sum())
        if best is None or inertia < best[2]:
            best = (labels, C, inertia)
    return best


def _kmeanspp(X, k, rng):
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = ((X[:, None, :] - np.array(C)[None]) ** 2).sum(-1).min(1)
        p = d2 / d2.sum() if d2.sum() > 0 else None
        C.append(X[rng.choice(len(X), p=p)])
    return np.array(C)


def _log_gauss(X, mean, cov):
    d = X.shape[1]
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (X - mean).T)
    return -0.5 * (z**2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * d * np.log(2 * np.pi)


def gmm_em(X, k: int, max_iter: int = 200, tol: float = 1e-6, seed: int = 0,
           reg_covar: float = 1e-6):
    """Gaussian mixture (full covariance) fitted by EM, in log space.

    Original bugs: means were initialised in [0,1] while data lived around 150, giving
    zero densities and NaNs; no covariance regularisation; no convergence check; and
    the EM loop did not return the likelihood. Initialised from k-means here.
    Returns dict(means, covariances, weights, resp, labels, log_likelihood, n_iter).
    """
    X = np.asarray(X, float)
    N, d = X.shape
    labels0, means, _ = kmeans(X, k, seed=seed)
    covs = np.array([np.cov(X[labels0 == j].T) if (labels0 == j).sum() > d else np.cov(X.T)
                     for j in range(k)]).reshape(k, d, d) + reg_covar * np.eye(d)
    w = np.array([(labels0 == j).mean() for j in range(k)]).clip(1e-3)
    w /= w.sum()
    prev, n_iter = -np.inf, 0
    for n_iter in range(1, max_iter + 1):  # noqa: B007 (n_iter is returned)
        logp = np.stack([np.log(w[j]) + _log_gauss(X, means[j], covs[j]) for j in range(k)], 1)
        mx = logp.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(logp - mx).sum(1))
        resp = np.exp(logp - lse[:, None])
        ll = float(lse.sum())
        Nk = resp.sum(0) + 1e-12
        means = (resp.T @ X) / Nk[:, None]
        for j in range(k):
            diff = X - means[j]
            covs[j] = (resp[:, j, None] * diff).T @ diff / Nk[j] + reg_covar * np.eye(d)
        w = Nk / N
        if abs(ll - prev) < tol * max(1.0, abs(ll)):
            break
        prev = ll
    return {"means": means, "covariances": covs, "weights": w, "resp": resp,
            "labels": resp.argmax(1), "log_likelihood": ll, "n_iter": n_iter}

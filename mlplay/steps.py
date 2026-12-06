"""Step-by-step recordings of the scratch algorithms for the animation page."""
from __future__ import annotations

import numpy as np

from .scratch import _kmeanspp, gmm_em


def kmeans_steps(X, k: int, max_iter: int = 30, seed: int = 0):
    """Single-run Lloyd's k-means; returns a list of dicts (centroids, labels, inertia) per iteration.
    Entry 0 is the k-means++ seeding with labels assigned to the initial centroids."""
    X = np.asarray(X, float)
    C = _kmeanspp(X, k, np.random.default_rng(seed))
    hist = []
    for it in range(max_iter + 1):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        labels = d.argmin(1)
        hist.append({"iter": it, "centroids": C.copy(), "labels": labels, "inertia": float(d.min(1).sum())})
        newC = C.copy()
        for j in range(k):
            pts = X[labels == j]
            newC[j] = pts.mean(0) if len(pts) else X[d.min(1).argmax()]
        if np.allclose(newC, C):
            break
        C = newC
    return hist


def gmm_steps(X, k: int, n_steps: int = 15, seed: int = 0):
    """EM state after 1..n_steps iterations (the fit is deterministic, so each prefix is re-run)."""
    out = []
    for t in range(1, n_steps + 1):
        r = gmm_em(X, k, max_iter=t, tol=0.0, seed=seed)
        out.append({"iter": t, "means": r["means"], "covariances": r["covariances"],
                    "labels": r["labels"], "log_likelihood": r["log_likelihood"]})
    return out


def gd_path(x, y, lr: float = 0.1, n_steps: int = 40, start=(-1.5, 1.5)):
    """Gradient descent on standardised 1D linear regression y = w*x + b.
    Returns dict(path (n,2) of (w,b), loss list, grid (W,B,L)). Loss is MSE/2 on standardised data."""
    x = (np.asarray(x, float) - np.mean(x)) / (np.std(x) or 1.0)
    y = (np.asarray(y, float) - np.mean(y)) / (np.std(y) or 1.0)

    def loss(w, b):
        return float(((w * x + b - y) ** 2).mean() / 2)

    w, b = start
    path, losses = [(w, b)], [loss(w, b)]
    for _ in range(n_steps):
        err = w * x + b - y
        w, b = w - lr * (err * x).mean(), b - lr * err.mean()
        path.append((w, b)); losses.append(loss(w, b))
    path = np.array(path)
    ws = np.linspace(min(-2, path[:, 0].min() - .2), max(2, path[:, 0].max() + .2), 80)
    bs = np.linspace(min(-2, path[:, 1].min() - .2), max(2, path[:, 1].max() + .2), 80)
    W, B = np.meshgrid(ws, bs)
    L = ((W[..., None] * x + B[..., None] - y) ** 2).mean(-1) / 2
    return {"path": path, "loss": losses, "grid": (W, B, L)}

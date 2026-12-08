"""Grid vs random hyperparameter search on a 2-parameter RBF SVM (C, gamma), log-spaced."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

C_RANGE = (-2.0, 3.0)      # log10 C
GAMMA_RANGE = (-4.0, 1.0)  # log10 gamma


def cv_score(X, y, logC: float, logG: float, folds: int = 5, seed: int = 0) -> float:
    m = make_pipeline(StandardScaler(), SVC(C=10**logC, gamma=10**logG))
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    return float(cross_val_score(m, X, y, cv=cv, scoring="accuracy").mean())


def heatmap(X, y, res: int = 12, seed: int = 0):
    """Reference CV-accuracy surface on a res x res log grid. Returns (logC, logG, Z[g, c])."""
    cs, gs = np.linspace(*C_RANGE, res), np.linspace(*GAMMA_RANGE, res)
    Z = np.array([[cv_score(X, y, c, g, seed=seed) for c in cs] for g in gs])
    return cs, gs, Z


def grid_points(budget: int):
    n = max(2, int(round(budget ** 0.5)))
    return [(c, g) for g in np.linspace(*GAMMA_RANGE, n) for c in np.linspace(*C_RANGE, n)]


def random_points(budget: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    return list(zip(rng.uniform(*C_RANGE, budget), rng.uniform(*GAMMA_RANGE, budget), strict=True))


def run_search(X, y, points, seed: int = 0):
    """Evaluate points in order. Returns dict(points, scores, best_so_far)."""
    scores = [cv_score(X, y, c, g, seed=seed) for c, g in points]
    return {"points": points, "scores": scores, "best_so_far": list(np.maximum.accumulate(scores))}

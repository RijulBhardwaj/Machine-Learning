"""Bias-variance lab and model explanation helpers."""
from __future__ import annotations

import numpy as np
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split, validation_curve

from .supervised import build_model

# model -> (hyperparameter swept, values, label of "complexity")
SWEEPS = {
    ("regression", "Polynomial Regression"): ("degree", list(range(1, 13))),
    ("regression", "Decision Tree"): ("max_depth", list(range(1, 16))),
    ("classification", "Decision Tree"): ("max_depth", list(range(1, 16))),
    ("classification", "KNN"): ("n_neighbors", list(range(30, 0, -1))),  # high k = simple
}


def complexity_curve(model: str, task: str, X, y, seed: int = 0, folds: int = 5):
    """Train and cross-validated score along a complexity axis. Returns (param, values, train, cv)
    where train/cv are (n_values, folds) arrays. Metric: R2 (regression) or accuracy."""
    param, values = SWEEPS[(task, model)]
    if param == "degree" and np.shape(X)[1] > 1:  # feature count explodes combinatorially
        values = [v for v in values if v <= 3]
    cv = (StratifiedKFold if task == "classification" else KFold)(folds, shuffle=True, random_state=seed)
    est = build_model(model, task)
    # the swept parameter lives inside a pipeline for some models; find its name
    key = next(k for k in est.get_params() if k.split("__")[-1] == param)
    tr, va = validation_curve(est, X, y, param_name=key, param_range=values, cv=cv,
                              scoring="accuracy" if task == "classification" else "r2")
    return param, values, tr, va


def explain(model, X, y, feature_names, task: str, seed: int = 0, n_repeats: int = 10):
    """Fit on a hold-out split, return permutation importance (on the test split) as sorted rows."""
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed,
                                          stratify=y if task == "classification" else None)
    model.fit(Xtr, ytr)
    r = permutation_importance(model, Xte, yte, n_repeats=n_repeats, random_state=seed,
                               scoring="accuracy" if task == "classification" else "r2")
    rows = [{"feature": f, "importance": float(m), "std": float(s)}
            for f, m, s in zip(feature_names, r.importances_mean, r.importances_std)]
    return sorted(rows, key=lambda r: -r["importance"]), model, Xte


def pdp(model, X, feature_idx: int, task: str, target_class: int = 0, grid: int = 30):
    """Partial dependence of one feature. Returns (grid_values, averaged_predictions)."""
    kw = {"response_method": "predict_proba" if task == "classification" and hasattr(model, "predict_proba")
          else "auto"}
    r = partial_dependence(model, X, [feature_idx], grid_resolution=grid, **kw)
    avg = np.asarray(r["average"])
    avg = avg[target_class] if avg.ndim == 3 or (avg.ndim == 2 and task == "classification" and avg.shape[0] > 1) \
        else avg[0]
    return np.asarray(r["grid_values"][0]), np.asarray(avg).ravel()

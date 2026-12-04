"""Supervised models, evaluation, decision boundary and learning-curve helpers."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import (StratifiedKFold, KFold, cross_val_score,
                                     learning_curve, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .scratch import LinearRegressionGD, RidgeClosedForm

CLASSIFIERS = ["KNN", "Logistic Regression", "Naive Bayes", "SVM", "Decision Tree"]
REGRESSORS = ["Linear Regression", "Linear Regression (scratch GD)", "Polynomial Regression",
              "Polynomial Regression (scratch GD)", "Ridge", "Ridge (scratch closed form)",
              "Decision Tree"]

# hyperparameter spec: name -> (kind, default, options/min, max)
HYPERPARAMS = {
    "KNN": {"n_neighbors": ("int", 5, 1, 30)},
    "Logistic Regression": {"C": ("log", 1.0, 0.01, 100.0)},
    "Naive Bayes": {},
    "SVM": {"C": ("log", 1.0, 0.01, 100.0), "kernel": ("choice", "rbf", ["linear", "rbf", "poly"])},
    "Decision Tree": {"max_depth": ("int", 3, 1, 15)},
    "Linear Regression": {},
    "Linear Regression (scratch GD)": {"lr": ("log", 0.1, 0.001, 0.5), "n_iter": ("int", 2000, 100, 5000)},
    "Polynomial Regression": {"degree": ("int", 3, 1, 8)},
    "Polynomial Regression (scratch GD)": {"degree": ("int", 3, 1, 6), "lr": ("log", 0.05, 0.001, 0.5),
                                            "n_iter": ("int", 3000, 100, 8000)},
    "Ridge": {"alpha": ("log", 1.0, 0.001, 1000.0)},
    "Ridge (scratch closed form)": {"alpha": ("log", 1.0, 0.001, 1000.0)},
}


def build_model(name: str, task: str, **p):
    """Build an unfitted sklearn-compatible estimator."""
    if task == "classification":
        if name == "KNN":
            return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=int(p.get("n_neighbors", 5))))
        if name == "Logistic Regression":
            return make_pipeline(StandardScaler(), LogisticRegression(C=float(p.get("C", 1.0)), max_iter=2000))
        if name == "Naive Bayes":
            return GaussianNB()
        if name == "SVM":
            return make_pipeline(StandardScaler(), SVC(C=float(p.get("C", 1.0)), kernel=p.get("kernel", "rbf")))
        if name == "Decision Tree":
            return DecisionTreeClassifier(max_depth=int(p.get("max_depth", 3)), random_state=0)
    else:
        deg = int(p.get("degree", 3))
        if name == "Linear Regression":
            return LinearRegression()
        if name == "Linear Regression (scratch GD)":
            return LinearRegressionGD(lr=float(p.get("lr", 0.1)), n_iter=int(p.get("n_iter", 2000)))
        if name == "Polynomial Regression":
            return make_pipeline(PolynomialFeatures(deg, include_bias=False), StandardScaler(), LinearRegression())
        if name == "Polynomial Regression (scratch GD)":
            return make_pipeline(PolynomialFeatures(deg, include_bias=False),
                                 LinearRegressionGD(lr=float(p.get("lr", 0.05)), n_iter=int(p.get("n_iter", 3000))))
        if name == "Ridge":
            return make_pipeline(StandardScaler(), Ridge(alpha=float(p.get("alpha", 1.0))))
        if name == "Ridge (scratch closed form)":
            return make_pipeline(StandardScaler(), RidgeClosedForm(alpha=float(p.get("alpha", 1.0))))
        if name == "Decision Tree":
            return DecisionTreeRegressor(max_depth=int(p.get("max_depth", 3)), random_state=0)
    raise ValueError(f"unknown {task} model {name!r}")


def evaluate(model, X, y, task: str, test_size: float = 0.25, seed: int = 0) -> dict:
    """Hold-out evaluation. Metrics are reported separately for train and test splits."""
    strat = y if task == "classification" else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=strat)
    model.fit(Xtr, ytr)
    ptr, pte = model.predict(Xtr), model.predict(Xte)
    out = {"Xtr": Xtr, "Xte": Xte, "ytr": ytr, "yte": yte, "pred_test": pte, "model": model,
           "n_train": len(ytr), "n_test": len(yte)}
    if task == "classification":
        out["train"] = {"accuracy": accuracy_score(ytr, ptr)}
        out["test"] = {"accuracy": accuracy_score(yte, pte)}
        out["confusion"] = confusion_matrix(yte, pte, labels=np.unique(y))
    else:
        for k, (yt, pr) in {"train": (ytr, ptr), "test": (yte, pte)}.items():
            out[k] = {"R2": r2_score(yt, pr), "RMSE": mean_squared_error(yt, pr) ** 0.5,
                      "MAE": mean_absolute_error(yt, pr)}
        out["residuals"] = yte - pte
    return out


def decision_boundary(name, task_params: dict, X, y, grid: int = 200, seed: int = 0):
    """2D decision regions. With >2 features, X is projected by PCA and a *fresh* model
    is fitted on the 2 components (it is not the model that was scored on all features).
    Returns (xx, yy, Z, X2, y, projected: bool, explained_variance_ratio or None)."""
    projected, evr = False, None
    if X.shape[1] > 2:
        Xs = StandardScaler().fit_transform(X)
        pca = PCA(2, random_state=seed).fit(Xs)
        X2, evr, projected = pca.transform(Xs), pca.explained_variance_ratio_, True
    else:
        X2 = np.asarray(X, float)
    m = build_model(name, "classification", **task_params).fit(X2, y)
    pad = 0.1 * (X2.max(0) - X2.min(0))
    lo, hi = X2.min(0) - pad, X2.max(0) + pad
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], grid), np.linspace(lo[1], hi[1], grid))
    Z = m.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    return xx, yy, Z, X2, y, projected, evr


def learning_curve_data(model, X, y, task: str, seed: int = 0):
    """5-fold CV learning curve: mean train/validation score vs training-set size."""
    cv = StratifiedKFold(5, shuffle=True, random_state=seed) if task == "classification" \
        else KFold(5, shuffle=True, random_state=seed)
    sizes, tr, va = learning_curve(model, X, y, cv=cv, train_sizes=np.linspace(0.2, 1.0, 6), shuffle=True, random_state=seed,
                                   scoring="accuracy" if task == "classification" else "r2")
    return sizes, tr, va


def compare_models(X, y, task: str, names=None, seed: int = 0, folds: int = 5):
    """Cross-validate default-hyperparameter models. Returns list of row dicts."""
    names = names or (CLASSIFIERS if task == "classification" else REGRESSORS)
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed) if task == "classification" \
        else KFold(folds, shuffle=True, random_state=seed)
    scoring = "accuracy" if task == "classification" else "r2"
    rows = []
    for n in names:
        defaults = {k: v[1] for k, v in HYPERPARAMS.get(n, {}).items()}
        s = cross_val_score(build_model(n, task, **defaults), X, y, cv=cv, scoring=scoring)
        rows.append({"model": n, f"CV {scoring} (mean)": round(float(s.mean()), 4),
                     "std": round(float(s.std()), 4), "folds": folds})
    return sorted(rows, key=lambda r: -r[f"CV {scoring} (mean)"])

"""Built-in datasets (sklearn only, no downloads)."""
from __future__ import annotations

import numpy as np
from sklearn import datasets as skd

CLASSIFICATION = ["iris", "wine", "breast_cancer", "moons", "blobs"]
REGRESSION = ["diabetes", "synthetic_curve"]
CLUSTERING = ["blobs", "moons", "iris", "wine", "breast_cancer"]


def load(name: str, n_samples: int = 300, noise: float = 0.25, seed: int = 0):
    """Return (X, y, feature_names, target_names). y may be class ids or a float target."""
    if name == "moons":
        X, y = skd.make_moons(n_samples=n_samples, noise=noise, random_state=seed)
        return X, y, ["x1", "x2"], ["class 0", "class 1"]
    if name == "blobs":
        X, y = skd.make_blobs(n_samples=n_samples, centers=3, cluster_std=1.0 + noise,
                              random_state=seed)
        return X, y, ["x1", "x2"], ["blob 0", "blob 1", "blob 2"]
    if name == "synthetic_curve":
        rng = np.random.default_rng(seed)
        x = np.sort(rng.uniform(-3, 3, n_samples))
        y = 0.5 * x**3 - x**2 + 2 * x + rng.normal(0, 1 + 4 * noise, n_samples)
        return x.reshape(-1, 1), y, ["x"], None
    loaders = {"iris": skd.load_iris, "wine": skd.load_wine,
               "breast_cancer": skd.load_breast_cancer, "diabetes": skd.load_diabetes}
    if name not in loaders:
        raise ValueError(f"unknown dataset {name!r}")
    d = loaders[name]()
    names = list(d.target_names) if hasattr(d, "target_names") else None
    return d.data, d.target, list(d.feature_names), names

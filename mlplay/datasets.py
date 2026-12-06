"""Built-in datasets (sklearn only, no downloads)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import datasets as skd

CLASSIFICATION = ["iris", "wine", "breast_cancer", "moons", "blobs"]
REGRESSION = ["diabetes", "synthetic_curve", "sine_small"]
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
    if name == "sine_small":  # tiny noisy sample: n=40 from sin(x), noise std = `noise`
        rng = np.random.default_rng(seed)
        x = np.sort(rng.uniform(0, 2 * np.pi, 40))
        return x.reshape(-1, 1), np.sin(x) + rng.normal(0, noise, 40), ["x"], None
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


def from_csv(df, target: str, task: str, max_rows: int = 5000):
    """Turn an uploaded DataFrame into (X, y, feature_names, target_names).
    Keeps numeric feature columns only, drops rows with missing values, caps rows for speed."""
    if target not in df.columns:
        raise ValueError(f"target column {target!r} not found")
    feats = [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c])]
    if not feats:
        raise ValueError("no numeric feature columns found")
    d = df[feats + [target]].dropna().head(max_rows)
    if len(d) < 20:
        raise ValueError("need at least 20 complete rows")
    if task == "classification":
        cat = d[target].astype("category")
        codes, names = cat.cat.codes.to_numpy(), [str(c) for c in cat.cat.categories]
        if len(names) > 20 or len(names) < 2:
            raise ValueError("classification target needs 2-20 distinct values")
        y = codes
    else:
        y = pd.to_numeric(d[target], errors="raise").to_numpy(float)
        names = None
    return d[feats].to_numpy(float), y, feats, names

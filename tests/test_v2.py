import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from mlplay import datasets, lab, steps
from mlplay import supervised as sup
from mlplay.decomp import LDAScratch, PCAScratch


@pytest.mark.parametrize("loader", [load_iris, load_wine])
def test_pca_matches_sklearn(loader):
    X = StandardScaler().fit_transform(loader().data)
    a, b = PCAScratch(3).fit(X), PCA(3).fit(X)
    assert np.allclose(a.explained_variance_ratio_, b.explained_variance_ratio_)
    assert np.allclose(np.abs(a.components_), np.abs(b.components_), atol=1e-6)
    full = PCAScratch(X.shape[1]).fit(X)
    assert np.allclose(full.inverse_transform(full.transform(X)), X, atol=1e-6)


@pytest.mark.parametrize("loader", [load_iris, load_wine])
def test_lda_matches_sklearn(loader):
    d = loader()
    X = StandardScaler().fit_transform(d.data)
    Z = LDAScratch(2).fit_transform(X, d.target)
    R = LinearDiscriminantAnalysis(n_components=2).fit_transform(X, d.target)
    for i in range(2):
        assert abs(np.corrcoef(Z[:, i], R[:, i])[0, 1]) > 0.999


def test_kmeans_steps_inertia_monotone():
    X, *_ = datasets.load("blobs")
    h = steps.kmeans_steps(X, 3)
    assert len(h) > 1 and all(h[i + 1]["inertia"] <= h[i]["inertia"] + 1e-9 for i in range(len(h) - 1))


def test_gmm_steps_likelihood_nondecreasing():
    X, *_ = datasets.load("blobs")
    h = steps.gmm_steps(X, 3, n_steps=8)
    assert all(h[i + 1]["log_likelihood"] >= h[i]["log_likelihood"] - 1e-6 for i in range(7))


def test_gd_path_descends_and_diverges():
    x = np.linspace(-1, 1, 50)
    y = 2 * x + 1
    ok = steps.gd_path(x, y, lr=0.1)
    assert ok["loss"][-1] < ok["loss"][0]
    assert steps.gd_path(x, y, lr=5.0)["loss"][-1] > ok["loss"][0]


def test_complexity_curve_shows_overfitting():
    X, y, *_ = datasets.load("synthetic_curve", noise=0.4)
    _, values, tr, va = lab.complexity_curve("Decision Tree", "regression", X, y)
    assert tr.mean(1)[-1] > va.mean(1)[-1] and tr.shape[0] == len(values)


def test_permutation_importance_and_pdp():
    X, y, feats, _ = datasets.load("iris")
    rows, model, _ = lab.explain(sup.build_model("Decision Tree", "classification", max_depth=3), X, y, feats,
                                 "classification")
    assert rows[0]["importance"] >= rows[-1]["importance"] and rows[0]["importance"] > 0
    g, avg = lab.pdp(model, X, 2, "classification", target_class=0)
    assert len(g) == len(avg)
    Xr, yr, fr, _ = datasets.load("diabetes")
    _, m, _ = lab.explain(sup.build_model("Ridge", "regression"), Xr, yr, fr, "regression")
    g, avg = lab.pdp(m, Xr, 0, "regression")
    assert len(g) == len(avg)


def test_from_csv():
    df = pd.DataFrame({"a": np.arange(40.0), "b": np.arange(40.0) % 7, "t": ["x", "y"] * 20, "s": ["q"] * 40})
    X, y, f, names = datasets.from_csv(df, "t", "classification")
    assert X.shape == (40, 2) and names == ["x", "y"] and set(y) == {0, 1}
    with pytest.raises(ValueError):
        datasets.from_csv(df, "missing", "classification")


def test_poly_sweep_capped_on_many_features():
    X, y, *_ = datasets.load("diabetes")
    _, values, tr, va = lab.complexity_curve("Polynomial Regression", "regression", X, y)
    assert max(values) == 3 and va.mean(1)[2] < va.mean(1)[0]  # degree 3 overfits vs linear


def test_sine_small_default_lab_shows_overfitting():
    X, y, *_ = datasets.load("sine_small", noise=0.6)
    assert X.shape == (40, 1)
    _, values, tr, va = lab.complexity_curve("Polynomial Regression", "regression", X, y)
    assert max(values) == 12
    cv, train = va.mean(1), tr.mean(1)
    # CV error (1 - R2) rises at high degree while train score keeps improving
    assert cv[-1] < cv.max() - 0.15 and cv[-1] < cv[2]
    assert train[-1] > train[2] and (train[-1] - cv[-1]) > 0.4


def test_search_grid_vs_random():
    from mlplay import search
    X, y, *_ = datasets.load("moons", noise=0.35)
    g = search.run_search(X, y, search.grid_points(9))
    r = search.run_search(X, y, search.random_points(9, seed=1))
    assert len(g["points"]) == 9 == len(r["points"])
    for res in (g, r):
        assert all(b >= a for a, b in zip(res["best_so_far"], res["best_so_far"][1:], strict=False))
        assert res["best_so_far"][-1] == max(res["scores"])

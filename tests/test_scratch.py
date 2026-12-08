import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from mlplay.scratch import LinearRegressionGD, RidgeClosedForm, gmm_em, kmeans


def _reg():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 3)) * [1, 10, 100]
    return X, X @ [2.0, -0.5, 0.03] + 7 + rng.normal(0, .1, 80)


def test_linear_gd_matches_sklearn():
    X, y = _reg()
    a, b = LinearRegressionGD(n_iter=5000).fit(X, y), LinearRegression().fit(X, y)
    assert np.allclose(a.coef_, b.coef_, rtol=1e-3, atol=1e-3)
    assert abs(a.intercept_ - b.intercept_) < 1e-2
    assert a.cost_history_[-1] < a.cost_history_[0]


def test_ridge_matches_sklearn():
    X, y = _reg()
    for alpha in (0.1, 5.0, 100.0):
        a, b = RidgeClosedForm(alpha).fit(X, y), Ridge(alpha).fit(X, y)
        assert np.allclose(a.coef_, b.coef_) and np.isclose(a.intercept_, b.intercept_)


def test_kmeans_matches_sklearn():
    X, _ = make_blobs(300, centers=3, random_state=0)
    labels, C, inertia = kmeans(X, 3)
    sk = KMeans(3, n_init=10, random_state=0).fit(X)
    assert adjusted_rand_score(sk.labels_, labels) > 0.99
    assert np.isclose(inertia, sk.inertia_, rtol=1e-3)
    assert len(C) == 3


def test_kmeans_keeps_k_clusters_with_duplicates():
    X = np.array([[0., 0]] * 5 + [[10, 10]] * 5)
    _, C, _ = kmeans(X, 3)
    assert C.shape == (3, 2) and np.isfinite(C).all()


def test_gmm_matches_sklearn_on_unscaled_data():
    X, _ = make_blobs(300, centers=2, cluster_std=2, center_box=(150, 190), random_state=0)
    r = gmm_em(X, 2)
    sk = GaussianMixture(2, random_state=0, n_init=3).fit(X)
    assert np.isfinite(r["log_likelihood"])
    assert abs(r["log_likelihood"] / len(X) - sk.score(X)) < 0.02
    assert adjusted_rand_score(sk.predict(X), r["labels"]) > 0.95
    assert np.isclose(r["weights"].sum(), 1)

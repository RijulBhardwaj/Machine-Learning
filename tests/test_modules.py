import numpy as np
import pytest

from mlplay import datasets
from mlplay import supervised as sup
from mlplay import unsupervised as uns


@pytest.mark.parametrize("name", datasets.CLASSIFICATION + datasets.REGRESSION)
def test_datasets(name):
    X, y, f, _ = datasets.load(name)
    assert len(X) == len(y) and X.shape[1] == len(f)


@pytest.mark.parametrize("name", sup.CLASSIFIERS)
def test_classifiers_beat_chance_on_iris(name):
    X, y, _, _ = datasets.load("iris")
    r = sup.evaluate(sup.build_model(name, "classification"), X, y, "classification")
    assert r["test"]["accuracy"] > 0.8
    assert r["confusion"].sum() == r["n_test"]


@pytest.mark.parametrize("name", sup.REGRESSORS)
def test_regressors_on_curve(name):
    X, y, _, _ = datasets.load("synthetic_curve")
    r = sup.evaluate(sup.build_model(name, "regression"), X, y, "regression")
    assert np.isfinite(r["test"]["RMSE"]) and len(r["residuals"]) == r["n_test"]


def test_boundary_projects_when_many_features():
    X, y, _, _ = datasets.load("wine")
    xx, yy, Z, X2, _, projected, evr = sup.decision_boundary("KNN", {}, X, y, grid=30)
    assert projected and X2.shape[1] == 2 and Z.shape == xx.shape and 0 < evr.sum() <= 1


def test_boundary_no_projection_for_2d():
    X, y, _, _ = datasets.load("moons")
    assert not sup.decision_boundary("SVM", {}, X, y, grid=20)[5]


def test_learning_curve_and_compare():
    X, y, _, _ = datasets.load("iris")
    s, tr, va = sup.learning_curve_data(sup.build_model("KNN", "classification"), X, y, "classification")
    assert tr.shape == va.shape == (len(s), 5)
    rows = sup.compare_models(X, y, "classification", names=["KNN", "Naive Bayes"])
    assert len(rows) == 2 and rows[0]["CV accuracy (mean)"] >= rows[1]["CV accuracy (mean)"]


@pytest.mark.parametrize("algo", uns.ALGORITHMS)
def test_clustering_blobs(algo):
    X, y, _, _ = datasets.load("blobs", noise=-0.5)
    labels = uns.fit_cluster(algo, X, k=3, eps=1.0)
    assert len(labels) == len(X)
    if algo != "DBSCAN":
        assert uns.ari(y, labels) > 0.8


def test_sweep_pca_silhouette():
    X, _, _, _ = datasets.load("iris")
    rows = uns.k_sweep(X, range(2, 5))
    assert rows[0]["inertia"] > rows[-1]["inertia"] and rows[0]["silhouette"] > 0.4
    assert np.isclose(uns.pca_variance(X).sum(), 1)
    assert uns.silhouette(X, np.zeros(len(X), int)) is None


@pytest.mark.parametrize("name", sup.CLASSIFIERS)
def test_learning_curve_all_classifiers_on_class_sorted_data(name):
    X, y, _, _ = datasets.load("iris")  # sorted by class: needs shuffling inside learning_curve
    s, tr, va = sup.learning_curve_data(sup.build_model(name, "classification"), X, y, "classification")
    assert np.isfinite(va).all()

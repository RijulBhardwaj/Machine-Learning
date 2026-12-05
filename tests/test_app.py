import pathlib

import pytest
from streamlit.testing.v1 import AppTest as _AT

ROOT = pathlib.Path(__file__).resolve().parent.parent


class AppTest:
    @staticmethod
    def from_file(path, **kw):
        return _AT.from_file(str(ROOT / path), **kw)

PAGES = ["app_pages/home.py", "app_pages/supervised_page.py",
         "app_pages/unsupervised_page.py", "app_pages/compare_page.py",
         "app_pages/steps_page.py", "app_pages/lab_page.py", "app_pages/explain_page.py",
         "app_pages/decomp_page.py"]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = AppTest.from_file(page, default_timeout=120).run()
    assert not at.exception


def test_supervised_regression_and_model_switch():
    at = AppTest.from_file("app_pages/supervised_page.py", default_timeout=120).run()
    at.sidebar.selectbox[0].select("wine").run()
    assert not at.exception
    at.sidebar.radio[0].set_value("regression").run()
    assert not at.exception


def test_unsupervised_dbscan():
    at = AppTest.from_file("app_pages/unsupervised_page.py", default_timeout=120).run()
    at.sidebar.selectbox[1].select("DBSCAN").run()
    assert not at.exception


def test_main_entry():
    assert not AppTest.from_file("streamlit_app.py", default_timeout=120).run().exception


def test_steps_other_algorithms():
    at = AppTest.from_file("app_pages/steps_page.py", default_timeout=120).run()
    for opt in ["K-Means", "Gaussian mixture (EM)"]:
        at.sidebar.radio[0].set_value(opt).run()
        assert not at.exception

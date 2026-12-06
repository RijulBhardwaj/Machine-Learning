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
         "app_pages/decomp_page.py", "app_pages/search_page.py"]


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


def test_csv_upload_drives_supervised_page():
    import numpy as np
    rng = np.random.default_rng(0)
    rows = ["f1,f2,label"] + [f"{a:.3f},{b:.3f},{'p' if a + b > 0 else 'n'}"
                              for a, b in rng.normal(size=(60, 2))]
    at = AppTest.from_file("app_pages/supervised_page.py", default_timeout=120).run()
    at.sidebar.file_uploader[0].upload("mine.csv", "\n".join(rows).encode(), "text/csv").run()
    assert not at.exception
    assert any("uploaded CSV (mine.csv)" in c.value for c in at.caption)
    assert not at.sidebar.error


def test_bad_csv_falls_back():
    at = AppTest.from_file("app_pages/supervised_page.py", default_timeout=120).run()
    at.sidebar.file_uploader[0].upload("bad.csv", b"a,b\nx,y\n", "text/csv").run()
    assert not at.exception and at.sidebar.error


def test_lab_slider_and_quiz_feedback():
    at = AppTest.from_file("app_pages/lab_page.py", default_timeout=120).run()
    at.select_slider[0].set_value(12).run()
    assert not at.exception
    qs = [r for r in at.radio if r.key and r.key.startswith("lab_q")]
    qs[0].set_value("Overfitting").run()
    assert any("Correct" in s.value for s in at.success)
    at.radio[[r.key for r in at.radio].index("lab_q0")].set_value("Good fit").run()
    assert any("Not quite" in e.value for e in at.error)

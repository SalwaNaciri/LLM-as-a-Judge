from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
RESULTS = Path(__file__).parent / "fixtures" / "dashboard_results"


def run_app(monkeypatch, root: Path) -> AppTest:
    monkeypatch.setenv("DASHBOARD_RESULTS_ROOT", str(root))
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    return app


def test_app_starts_without_any_result_file(monkeypatch, tmp_path):
    app = run_app(monkeypatch, tmp_path)
    assert not app.exception
    assert len(app.sidebar.radio[0].options) == 5


def test_every_section_renders_without_results(monkeypatch, tmp_path):
    app = run_app(monkeypatch, tmp_path)
    for section in app.sidebar.radio[0].options:
        app.sidebar.radio[0].set_value(section).run()
        assert not app.exception, section
        assert app.header[0].value


def test_every_section_renders_with_fixture_results(monkeypatch):
    app = run_app(monkeypatch, RESULTS)
    for section in app.sidebar.radio[0].options:
        app.sidebar.radio[0].set_value(section).run()
        assert not app.exception, section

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


def select(app: AppTest, section: str) -> AppTest:
    app.sidebar.radio[0].set_value(section).run()
    assert not app.exception, section
    return app


def test_overview_shows_dataset_and_run_counts(monkeypatch):
    app = select(run_app(monkeypatch, RESULTS), "Vue d'ensemble")
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Questions"] == "220"
    assert metrics["Catégories"] == "12"
    assert metrics["QCM / ouvertes"] == "200 / 20"
    assert metrics["Réponses"] == "13"
    assert metrics["Modèles"] == "3"


def test_ranking_leaderboard_matches_persisted_file(monkeypatch):
    import json

    persisted = json.loads(
        (RESULTS / "rankings" / "ranking_pairwise_fixture.json").read_text(
            encoding="utf-8"
        )
    )
    app = select(run_app(monkeypatch, RESULTS), "Classement")
    shown = app.dataframe[0].value
    assert list(shown["model"]) == [row["model"] for row in persisted["ranking"]]
    assert list(shown["wins"]) == [row["wins"] for row in persisted["ranking"]]


def test_reliability_section_reads_reports(monkeypatch):
    app = select(run_app(monkeypatch, RESULTS), "Fiabilité du juge")
    labels = {m.label for m in app.metric}
    assert {"Taux d'inversion", "ICC(1,1) overall_score"} <= labels
    assert len(app.tabs) == 4


def test_model_filter_applies_to_comparison(monkeypatch):
    app = run_app(monkeypatch, RESULTS)
    app.sidebar.multiselect[2].set_value(["model_alpha"]).run()
    app = select(app, "Comparaison des modèles")
    assert list(app.dataframe[0].value["model"]) == ["model_alpha"]


def test_details_section_shows_judge_justification(monkeypatch):
    app = select(run_app(monkeypatch, RESULTS), "Détails")
    assert app.selectbox[0].value == "q001"
    assert any("Justification du juge" in md.value for md in app.markdown)

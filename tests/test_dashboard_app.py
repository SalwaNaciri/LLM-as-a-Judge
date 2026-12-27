import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
RESULTS = Path(__file__).parent / "fixtures" / "dashboard_results"


def run_app(
    monkeypatch, run_dir: Path | None, runs_root: Path | None = None
) -> AppTest:
    if run_dir is None:
        monkeypatch.delenv("DASHBOARD_RUN_DIR", raising=False)
    else:
        monkeypatch.setenv("DASHBOARD_RUN_DIR", str(run_dir))
    if runs_root is not None:
        monkeypatch.setenv("DASHBOARD_RUNS_ROOT", str(runs_root))
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    return app


def required_only_run(tmp_path: Path) -> Path:
    run_dir = tmp_path / "judge_runs" / "r1"
    for name in ("responses", "evaluations"):
        (run_dir / name).mkdir(parents=True)
        shutil.copy(next((RESULTS / name).glob("*run_fixture.json")), run_dir / name)
    return run_dir


def test_no_run_shows_clear_error(monkeypatch, tmp_path):
    app = run_app(monkeypatch, None, runs_root=tmp_path / "empty")
    assert not app.exception
    assert app.error and "aucun run" in app.error[0].value


def test_missing_required_folder_shows_clear_error(monkeypatch, tmp_path):
    run_dir = tmp_path / "r1"
    (run_dir / "responses").mkdir(parents=True)
    (run_dir / "responses" / "r.json").write_text(
        json.dumps([{"a": 1}]), encoding="utf-8"
    )
    app = run_app(monkeypatch, run_dir)
    assert not app.exception
    assert app.error and "evaluations" in app.error[0].value


def test_latest_run_is_used_by_default(monkeypatch, tmp_path):
    run_dir = required_only_run(tmp_path)
    app = run_app(monkeypatch, None, runs_root=run_dir.parent)
    assert not app.exception and not app.error
    assert any("r1" in caption.value for caption in app.sidebar.caption)


def test_every_section_renders_with_required_data_only(monkeypatch, tmp_path):
    app = run_app(monkeypatch, required_only_run(tmp_path))
    assert not app.exception and not app.error
    assert len(app.sidebar.radio[0].options) == 5
    assert any("pairwise" in info.value for info in app.sidebar.info)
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


# --- rapports de fiabilité incomplets ou mal formés -------------------------

BROKEN_REPORTS = [
    {},
    {"global": None},
    {"global": {"accuracy": {"spearman": 0.5}}},
    {"global": {"flip": "oops", "position_a_win": None}},
    {"summary": "oops", "global": {"overall_score": {}}},
    {"by_model": {"m": {}}, "per_model": {"m": {}}},
    {"by_model": {"m": None}, "per_model": {"m": None}, "unstable_items": "oops"},
]


def run_with_reports(monkeypatch, tmp_path: Path, report: object) -> AppTest:
    run_dir = tmp_path / "run"
    shutil.copytree(RESULTS, run_dir)
    for path in (run_dir / "reports").glob("*.json"):
        path.write_text(json.dumps(report), encoding="utf-8")
    return select(run_app(monkeypatch, run_dir), "Fiabilité du juge")


@pytest.mark.parametrize("report", BROKEN_REPORTS)
def test_incomplete_reports_never_crash_the_reliability_page(
    monkeypatch, tmp_path, report
):
    app = run_with_reports(monkeypatch, tmp_path, report)
    assert len(app.tabs) == 4


def test_incomplete_report_shows_a_warning_naming_the_file(monkeypatch, tmp_path):
    app = run_with_reports(
        monkeypatch, tmp_path, {"global": {"accuracy": {"spearman": 0.5}}}
    )
    warnings = [w.value for w in app.warning]
    assert any("human_agreement.json" in w for w in warnings)


def test_invalid_json_report_is_skipped_with_a_warning(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    shutil.copytree(RESULTS, run_dir)
    (run_dir / "reports" / "position_bias.json").write_text(
        "{not json", encoding="utf-8"
    )
    app = select(run_app(monkeypatch, run_dir), "Fiabilité du juge")
    assert "Taux d'inversion" not in {m.label for m in app.metric}

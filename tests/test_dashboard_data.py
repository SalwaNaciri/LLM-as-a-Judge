import json
from pathlib import Path

from dashboard.data import (
    apply_filters,
    filter_options,
    load_bundle,
    load_questions,
    load_rankings,
    load_records,
    load_reports,
)

FIXTURES = Path(__file__).parent / "fixtures"
RESULTS = FIXTURES / "dashboard_results"
QUESTIONS = (
    Path(__file__).resolve().parents[1] / "data" / "benchmark" / "benchmark.json"
)


def test_load_records_concatenates_and_skips_samples_and_broken_files():
    warnings = []
    frame, used = load_records(RESULTS / "responses", warnings=warnings)
    assert len(frame) == 13
    assert set(frame["source_file"]) == {"run_fixture.json"}
    assert [Path(p).name for p in used] == ["run_fixture.json"]
    assert len(warnings) == 1 and "broken.json" in warnings[0]

    with_samples, _ = load_records(
        RESULTS / "responses", include_samples=True, warnings=[]
    )
    assert "model_demo" in set(with_samples["model"])


def test_missing_folders_return_empty_frames(tmp_path):
    frame, used = load_records(tmp_path / "absent")
    assert frame.empty and used == []
    ranking, h2h, files = load_rankings(tmp_path / "absent")
    assert ranking.empty and h2h.empty and files == []
    assert load_reports(tmp_path / "absent") == {}
    assert load_questions(tmp_path / "absent.json").empty


def test_non_list_json_is_reported(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps({"a": 1}), encoding="utf-8")
    warnings = []
    frame, _ = load_records(tmp_path, warnings=warnings)
    assert frame.empty and "liste JSON" in warnings[0]


def test_rankings_accept_persisted_dict_and_plain_list(tmp_path):
    ranking, h2h, _ = load_rankings(RESULTS / "rankings")
    assert list(ranking["model"]) == ["model_gamma", "model_alpha", "model_beta"]
    assert len(h2h) == 3

    (tmp_path / "ranking.json").write_text(
        json.dumps([{"model": "a", "wins": 1, "rank": 1}]), encoding="utf-8"
    )
    ranking, h2h, _ = load_rankings(tmp_path)
    assert list(ranking["model"]) == ["a"] and h2h.empty


def test_reports_only_known_names(tmp_path):
    (tmp_path / "position_bias.json").write_text(
        json.dumps({"global": {}}), encoding="utf-8"
    )
    (tmp_path / "other.json").write_text(json.dumps({"x": 1}), encoding="utf-8")
    assert set(load_reports(tmp_path)) == {"position_bias"}


def test_bundle_joins_question_metadata_for_filters():
    bundle = load_bundle(RESULTS, QUESTIONS)
    assert not bundle.is_empty()
    assert len(bundle.evaluations) == 13
    assert set(bundle.evaluations["category"]) == {
        "general_knowledge",
        "college_physics",
        "sociology",
    }
    options = filter_options(bundle)
    assert options["model"] == ["model_alpha", "model_beta", "model_gamma"]
    assert "sociology" in options["category"]
    assert options["question_type"] == ["multiple_choice", "open_ended"]


def test_bundle_with_empty_root_is_empty_but_valid(tmp_path):
    bundle = load_bundle(tmp_path, tmp_path / "no_questions.json")
    assert bundle.is_empty()
    assert bundle.reports == {} and bundle.warnings == []
    assert filter_options(bundle) == {"category": [], "question_type": [], "model": []}


def test_apply_filters_on_models_categories_and_pairs():
    bundle = load_bundle(RESULTS, QUESTIONS)
    only_alpha = apply_filters(bundle.evaluations, models=["model_alpha"])
    assert set(only_alpha["model"]) == {"model_alpha"}

    physics = apply_filters(bundle.responses, categories=["college_physics"])
    assert set(physics["question_id"]) == {"q021"}

    pairs = apply_filters(bundle.pairwise, models=["model_alpha", "model_beta"])
    assert len(pairs) == 8
    assert all(set(p) == {"model_alpha", "model_beta"} for p in pairs["pair"])

    assert len(apply_filters(bundle.evaluations)) == 13

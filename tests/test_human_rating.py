import json
from pathlib import Path

import pytest

from src.reliability.human_rating import (
    CRITERIA,
    TEMPLATE_COLUMNS,
    blinding_key_file,
    build_rating_template,
    key_ratings,
    read_csv,
    sample_manifest,
    select_sample,
    unblind_ratings,
    validate_ratings,
    write_csv,
)

BENCHMARK = (
    Path(__file__).resolve().parents[1] / "data" / "benchmark" / "benchmark.json"
)


def synthetic_questions():
    """12 catégories, deux types de questions, tailles inégales."""
    questions = []
    for c in range(12):
        size = 3 + 2 * c
        for i in range(size):
            questions.append(
                {
                    "question_id": f"c{c:02d}q{i:02d}",
                    "category": f"cat{c:02d}",
                    "question_type": "open_ended" if c >= 10 else "multiple_choice",
                    "language": "fr" if i % 2 else "en",
                    "question": f"Question {c}-{i}",
                    "reference_answer": "réf",
                    "choices": ["a", "b", "c", "d"] if c < 10 else None,
                }
            )
    return questions


def responses_for(question_ids, models=("alpha", "beta", "gamma")):
    return [
        {
            "question_id": qid,
            "model": m,
            "response": f"{m} répond {qid}",
            "status": "success",
        }
        for qid in question_ids
        for m in models
    ]


def filled(rows, scorer="alice", score="4"):
    out = []
    for row in rows:
        row = dict(row)
        row.update({c: score for c in CRITERIA})
        row["scorer"] = scorer
        out.append(row)
    return out


# --- échantillon -------------------------------------------------------------


def test_sample_is_reproducible_and_covers_categories_and_types():
    questions = synthetic_questions()
    first = select_sample(questions, size=30, seed=7)
    second = select_sample(questions, size=30, seed=7)

    assert [q["question_id"] for q in first] == [q["question_id"] for q in second]
    assert len(first) == 30
    assert len({q["question_id"] for q in first}) == 30
    assert {q["category"] for q in first} == {f"cat{c:02d}" for c in range(12)}
    assert {q["question_type"] for q in first} == {"open_ended", "multiple_choice"}


def test_sample_changes_with_seed():
    questions = synthetic_questions()
    a = [q["question_id"] for q in select_sample(questions, seed=1)]
    b = [q["question_id"] for q in select_sample(questions, seed=2)]
    assert a != b


def test_sample_guarantees_rare_question_type():
    questions = synthetic_questions()
    # Un seul open_ended dans une grande catégorie : il doit quand même être tiré.
    for q in questions:
        q["question_type"] = "multiple_choice"
    questions[-1]["question_type"] = "open_ended"
    sample = select_sample(questions, size=12, seed=3)
    assert "open_ended" in {q["question_type"] for q in sample}


def test_sample_rejects_impossible_sizes():
    with pytest.raises(ValueError):
        select_sample(synthetic_questions(), size=5)


def test_manifest_records_seed_and_breakdown():
    sample = select_sample(synthetic_questions(), size=30, seed=42)
    manifest = sample_manifest(sample, seed=42, source="data/x.json")
    assert manifest["seed"] == 42
    assert manifest["size"] == 30
    assert sum(manifest["by_category"].values()) == 30
    assert manifest["question_ids"] == [q["question_id"] for q in sample]


def test_real_benchmark_sample_covers_12_categories_and_both_types():
    if not BENCHMARK.exists():
        pytest.skip("benchmark absent")
    sample = select_sample(BENCHMARK, size=30, seed=42)
    assert len(sample) == 30
    assert len({q["category"] for q in sample}) == 12
    assert {q["question_type"] for q in sample} == {"open_ended", "multiple_choice"}


# --- grille ------------------------------------------------------------------


def test_template_hides_model_identity():
    sample = select_sample(synthetic_questions(), size=12, seed=1)
    rows, key, missing = build_rating_template(
        sample, responses_for([q["question_id"] for q in sample])
    )

    assert missing == []
    assert len(rows) == 36 and len(key) == 36
    assert "model" not in TEMPLATE_COLUMNS
    for row in rows:
        assert set(row) == set(TEMPLATE_COLUMNS)
        assert all(row[c] == "" for c in CRITERIA)
        assert row["rating_id"] not in {"alpha", "beta", "gamma"}
    assert {entry["model"] for entry in key.values()} == {"alpha", "beta", "gamma"}


def test_template_skips_failed_responses_and_reports_missing_questions():
    sample = select_sample(synthetic_questions(), size=12, seed=1)
    ids = [q["question_id"] for q in sample]
    responses = responses_for(ids[1:])
    responses.append(
        {"question_id": ids[0], "model": "alpha", "response": "x", "status": "error"}
    )
    responses.append(
        {
            "question_id": "hors_echantillon",
            "model": "alpha",
            "response": "x",
            "status": "success",
        }
    )
    rows, _, missing = build_rating_template(sample, responses)
    assert missing == [ids[0]]
    assert len(rows) == 33


def test_template_order_is_reproducible_but_shuffled():
    sample = select_sample(synthetic_questions(), size=12, seed=1)
    responses = responses_for([q["question_id"] for q in sample])
    _, key1, _ = build_rating_template(sample, responses, seed=5, salt="s3cret")
    _, key2, _ = build_rating_template(
        sample, list(reversed(responses)), seed=5, salt="s3cret"
    )
    assert key1 == key2
    models_in_order = [entry["model"] for entry in key1.values()]
    assert models_in_order[:3] != ["alpha", "beta", "gamma"] or models_in_order[
        3:6
    ] != ["alpha", "beta", "gamma"]


def test_public_seed_alone_does_not_reveal_the_order():
    """La graine est commitée : sans le sel privé, l'ordre ne se reconstruit pas."""
    sample = select_sample(synthetic_questions(), size=12, seed=1)
    responses = responses_for([q["question_id"] for q in sample])
    _, salted_a, _ = build_rating_template(sample, responses, seed=42, salt="a" * 32)
    _, salted_b, _ = build_rating_template(sample, responses, seed=42, salt="b" * 32)
    _, unsalted_1, _ = build_rating_template(sample, responses, seed=42)
    _, unsalted_2, _ = build_rating_template(sample, responses, seed=42)
    assert salted_a != salted_b
    assert unsalted_1 != unsalted_2  # sans sel fourni : sel aléatoire à chaque fois


def test_key_file_keeps_salt_and_reads_both_formats():
    sample = select_sample(synthetic_questions(), size=12, seed=1)
    _, key, _ = build_rating_template(
        sample, responses_for([q["question_id"] for q in sample]), salt="x"
    )
    stored = blinding_key_file(key, salt="x", seed=42)
    assert stored["salt"] == "x" and stored["seed"] == 42
    assert key_ratings(stored) == key
    assert key_ratings(key) == key  # ancien format plat


def test_csv_round_trip_including_semicolon_files(tmp_path):
    sample = select_sample(synthetic_questions(), size=12, seed=1)
    rows, _, _ = build_rating_template(
        sample, responses_for([q["question_id"] for q in sample])
    )
    path = write_csv(rows, tmp_path / "grid.csv")
    assert read_csv(path)[0]["rating_id"] == rows[0]["rating_id"]

    semicolon = tmp_path / "excel.csv"
    semicolon.write_text(
        "rating_id;scorer;accuracy\nR001;bob;4\n", encoding="utf-8-sig"
    )
    assert read_csv(semicolon) == [
        {"rating_id": "R001", "scorer": "bob", "accuracy": "4"}
    ]


# --- validation --------------------------------------------------------------


def _grid():
    sample = select_sample(synthetic_questions(), size=12, seed=1)
    return build_rating_template(
        sample, responses_for([q["question_id"] for q in sample])
    )


def test_validation_accepts_complete_ratings_and_reports_coverage():
    rows, key, _ = _grid()
    ratings = filled(rows, "alice") + filled(rows[:18], "bob")
    report = validate_ratings(ratings, expected_rating_ids=list(key))
    assert report.ok
    assert report.coverage["alice"]["coverage"] == 1.0
    assert report.coverage["bob"]["valid_ratings"] == 18
    assert len(report.coverage["bob"]["missing_rating_ids"]) == 18


@pytest.mark.parametrize("bad", ["0", "6", "3.5", "abc", "-1", "", "²", "٣"])
def test_validation_rejects_out_of_range_or_missing(bad):
    rows, key, _ = _grid()
    ratings = filled(rows, "alice")
    ratings[0]["clarity"] = bad
    report = validate_ratings(ratings, expected_rating_ids=list(key))
    assert not report.ok
    assert report.errors[0]["field"] == "clarity"
    assert report.coverage["alice"]["valid_ratings"] == len(rows) - 1


def test_validation_requires_scorer_and_known_unique_ids():
    rows, key, _ = _grid()
    ratings = filled(rows[:3], "alice")
    ratings[0]["scorer"] = " "
    ratings[1]["rating_id"] = "R999"
    ratings.append(dict(ratings[2]))
    messages = {e["message"] for e in validate_ratings(ratings, list(key)).errors}
    assert messages == {
        "identité du correcteur manquante",
        "rating_id inconnu",
        "note en double pour ce correcteur",
    }


def test_validation_reports_missing_columns():
    report = validate_ratings([{"rating_id": "R001", "scorer": "a"}])
    assert not report.ok and "accuracy" in report.errors[0]["field"]


# --- levée de l'aveugle ------------------------------------------------------


def test_unblind_matches_judge_schema():
    rows, key, _ = _grid()
    ratings = filled(rows, "alice")
    ratings[0].update(
        {
            "accuracy": "5",
            "relevance": "4",
            "completeness": "3",
            "clarity": "2",
            "instruction_following": "1",
            "notes": "à revoir",
        }
    )
    records = unblind_ratings(ratings, key)

    assert len(records) == len(rows)
    first = next(r for r in records if r["rating_id"] == rows[0]["rating_id"])
    assert first["model"] == key[rows[0]["rating_id"]]["model"]
    assert first["overall_score"] == 3.0
    assert first["notes"] == "à revoir"
    for record in records:
        assert all(isinstance(record[c], int) for c in CRITERIA)
        assert {"question_id", "model", "overall_score", "scorer"} <= set(record)


def test_unblind_refuses_invalid_ratings():
    rows, key, _ = _grid()
    ratings = filled(rows, "alice")
    ratings[0]["accuracy"] = "9"
    with pytest.raises(ValueError):
        unblind_ratings(ratings, key)


def test_empty_or_header_only_grid_is_an_error(tmp_path):
    report = validate_ratings([], expected_rating_ids=["R001"])
    assert not report.ok and "grille vide" in report.errors[0]["message"]

    from scripts.human_rating import main

    _, key, _ = _grid()
    key_path = tmp_path / "key.json"
    key_path.write_text(json.dumps(key), encoding="utf-8")
    header_only = tmp_path / "ratings_empty.csv"
    write_csv([], header_only)
    assert read_csv(header_only) == []
    assert main(["--key", str(key_path), "validate", str(header_only)]) == 1
    assert main(["--key", str(key_path), "unblind", str(header_only)]) == 1


def test_validate_lists_every_empty_grid(tmp_path):
    from scripts.human_rating import _rows

    first, second = tmp_path / "ratings_a.csv", tmp_path / "ratings_b.csv"
    write_csv([], first)
    write_csv([], second)
    with pytest.raises(ValueError) as info:
        _rows([first, second])
    assert "ratings_a.csv" in str(info.value) and "ratings_b.csv" in str(info.value)


def test_unblind_refuses_partial_coverage_unless_allowed():
    rows, key, _ = _grid()
    ratings = filled(rows, "alice") + filled(rows[:5], "bob")
    with pytest.raises(ValueError, match="couverture partielle"):
        unblind_ratings(ratings, key)
    records = unblind_ratings(ratings, key, allow_partial=True)
    assert len(records) == len(rows) + 5


def test_template_from_run_dir_uses_all_judged_responses(tmp_path):
    from scripts.human_rating import main

    run_dir = tmp_path / "judge_runs" / "2026-12-17"
    (run_dir / "responses").mkdir(parents=True)
    benchmark = {"questions": synthetic_questions()}
    ids = [q["question_id"] for q in benchmark["questions"][:8]]
    (run_dir / "responses" / "judge_subset.json").write_text(
        json.dumps(responses_for(ids)), encoding="utf-8"
    )
    (run_dir / "manifest.json").write_text(json.dumps({"seed": 42}), encoding="utf-8")
    bench_path = tmp_path / "benchmark.json"
    bench_path.write_text(json.dumps(benchmark), encoding="utf-8")
    template, key_path = tmp_path / "grid.csv", tmp_path / "key.json"

    code = main(
        [
            "--benchmark", str(bench_path),
            "--key", str(key_path),
            "template", "--run-dir", str(run_dir), "--template", str(template),
        ]
    )  # fmt: skip

    assert code == 0
    rows = read_csv(template)
    assert len(rows) == 24
    assert "model" not in rows[0]
    stored = json.loads(key_path.read_text(encoding="utf-8"))
    assert len(stored["salt"]) == 32
    assert {"alpha", "beta", "gamma"} == {
        v["model"] for v in stored["ratings"].values()
    }
    assert (
        main(
            ["--key", str(key_path), "template", "--run-dir", str(tmp_path / "absent")]
        )
        == 1
    )


def test_template_from_run_dir_skips_answers_the_judge_did_not_score(tmp_path):
    from scripts.human_rating import main

    run_dir = tmp_path / "run"
    (run_dir / "responses").mkdir(parents=True)
    (run_dir / "evaluations").mkdir()
    benchmark = {"questions": synthetic_questions()}
    ids = [q["question_id"] for q in benchmark["questions"][:2]]
    (run_dir / "responses" / "r.json").write_text(
        json.dumps(responses_for(ids)), encoding="utf-8"
    )
    evaluations = [
        {"question_id": q, "model": m, "status": "success", "overall_score": 4.0}
        for q in ids
        for m in ("alpha", "beta", "gamma")
    ]
    evaluations[0]["status"] = "error"  # le juge a échoué sur cette réponse
    (run_dir / "evaluations" / "e.json").write_text(
        json.dumps(evaluations), encoding="utf-8"
    )
    bench_path = tmp_path / "benchmark.json"
    bench_path.write_text(json.dumps(benchmark), encoding="utf-8")
    template, key_path = tmp_path / "grid.csv", tmp_path / "key.json"

    code = main(
        [
            "--benchmark", str(bench_path),
            "--key", str(key_path),
            "template", "--run-dir", str(run_dir), "--template", str(template),
        ]
    )  # fmt: skip

    assert code == 0
    rows = read_csv(template)
    assert len(rows) == 5
    assert "overall_score" not in rows[0]
    ratings = json.loads(key_path.read_text(encoding="utf-8"))["ratings"]
    assert {"question_id": ids[0], "model": "alpha"} not in ratings.values()

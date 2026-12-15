"""Tests for the benchmark runner launcher and sampling."""

import json
from pathlib import Path

import pytest

from src.benchmark.runner import main, save_results, stratified_sample
from src.models.llm_client import LLMResponse


def _question(question_id, language, question_type):
    question = {
        "question_id": question_id,
        "language": language,
        "question_type": question_type,
        "question": f"Question {question_id}?",
    }
    if question_type == "multiple_choice":
        question["choices"] = ["A", "B", "C", "D"]
    return question


@pytest.fixture
def benchmark_path(tmp_path):
    questions = [
        _question("q001", "en", "open_ended"),
        _question("q002", "en", "multiple_choice"),
        _question("q003", "fr", "open_ended"),
        _question("q004", "fr", "multiple_choice"),
    ]
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps({"questions": questions}), encoding="utf-8")
    return path


def test_stratified_sample_is_deterministic_and_balanced():
    questions = [
        _question("en_open_1", "en", "open_ended"),
        _question("en_open_2", "en", "open_ended"),
        _question("en_mc_1", "en", "multiple_choice"),
        _question("en_mc_2", "en", "multiple_choice"),
        _question("fr_open_1", "fr", "open_ended"),
        _question("fr_open_2", "fr", "open_ended"),
        _question("fr_mc_1", "fr", "multiple_choice"),
        _question("fr_mc_2", "fr", "multiple_choice"),
    ]

    selected, manifest = stratified_sample(questions, 4, seed=7)
    selected_again, manifest_again = stratified_sample(questions, 4, seed=7)

    assert [question["question_id"] for question in selected] == [
        question["question_id"] for question in selected_again
    ]
    assert manifest == manifest_again
    assert manifest["selected"] == 4
    assert {
        (question["language"], question["question_type"])
        for question in selected
    } == {
        ("en", "open_ended"),
        ("en", "multiple_choice"),
        ("fr", "open_ended"),
        ("fr", "multiple_choice"),
    }
    assert set(manifest["strata"]) == {
        "en/open_ended",
        "en/multiple_choice",
        "fr/open_ended",
        "fr/multiple_choice",
    }


def test_cli_dry_run_prints_plan_without_calls(
    benchmark_path, tmp_path, capsys
):
    output_path = tmp_path / "responses.json"

    exit_code = main(
        [
            "--benchmark",
            str(benchmark_path),
            "--output",
            str(output_path),
            "--models",
            "groq",
            "--limit",
            "2",
            "--dry-run",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Planned API calls: 2" in captured.out
    assert "Dry run: no API calls made." in captured.out
    assert not output_path.exists()


def test_cli_sample_writes_manifest(
    benchmark_path, tmp_path, capsys
):
    output_path = tmp_path / "responses.json"

    exit_code = main(
        [
            "--benchmark",
            str(benchmark_path),
            "--output",
            str(output_path),
            "--models",
            "groq",
            "--sample",
            "4",
            "--seed",
            "11",
            "--dry-run",
        ]
    )

    manifest_path = tmp_path / "responses.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    captured = capsys.readouterr()

    assert exit_code == 0
    assert manifest["seed"] == 11
    assert manifest["requested"] == 4
    assert manifest["selected"] == 4
    assert len(manifest["question_ids"]) == 4
    assert "Sample manifest:" in captured.out


def test_cli_refuses_real_calls_without_real_flag(
    benchmark_path, tmp_path, capsys
):
    exit_code = main(
        [
            "--benchmark",
            str(benchmark_path),
            "--output",
            str(tmp_path / "responses.json"),
            "--models",
            "groq",
            "--limit",
            "1",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "without --real" in captured.err


def test_cli_typed_confirmation_can_abort(
    benchmark_path, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr("builtins.input", lambda _: "no")

    exit_code = main(
        [
            "--benchmark",
            str(benchmark_path),
            "--output",
            str(tmp_path / "responses.json"),
            "--models",
            "groq",
            "--limit",
            "2",
            "--real",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Aborted: no API calls made." in captured.out


def test_cli_limit_runs_only_the_selected_questions(
    benchmark_path, tmp_path, monkeypatch, capsys
):
    for env_var in ("GROQ_API_KEY", "ZAI_API_KEY", "COHERE_API_KEY"):
        monkeypatch.setenv(env_var, "test-key")

    calls = []

    class FakeClient:
        def generate(self, **kwargs):
            calls.append(kwargs)
            return LLMResponse(
                model=kwargs["model"],
                content="OK",
                latency_seconds=0.1,
                prompt_tokens=1,
                completion_tokens=1,
                total_tokens=2,
                cost_usd=0.0,
            )

    monkeypatch.setattr("src.benchmark.runner.LLMClient", FakeClient)

    output_path = tmp_path / "responses.json"
    exit_code = main(
        [
            "--benchmark",
            str(benchmark_path),
            "--output",
            str(output_path),
            "--models",
            "groq,zai,cohere",
            "--limit",
            "3",
            "--real",
            "--yes",
        ]
    )

    records = json.loads(output_path.read_text(encoding="utf-8"))
    assert exit_code == 0
    assert len(records) == 9
    assert {record["question_id"] for record in records} == {
        "q001",
        "q002",
        "q003",
    }
    assert len(calls) == 9
    assert "Calls made / planned: 9 / 9" in capsys.readouterr().out


def test_cli_real_default_budget_covers_the_worst_case_plan(
    benchmark_path, tmp_path, monkeypatch, capsys
):
    captured = {}

    def fake_run_benchmark_file(
        benchmark_path,
        output_path,
        models=None,
        client=None,
        *,
        questions=None,
        max_total_calls=None,
        stats=None,
    ):
        captured["questions"] = questions
        captured["max_total_calls"] = max_total_calls
        captured["planned_calls"] = stats.planned_calls
        stats.calls_made = 0
        return [], Path(output_path)

    monkeypatch.setattr(
        "src.benchmark.runner.run_benchmark_file",
        fake_run_benchmark_file,
    )

    exit_code = main(
        [
            "--benchmark",
            str(benchmark_path),
            "--output",
            str(tmp_path / "responses.json"),
            "--models",
            "groq,zai,cohere",
            "--limit",
            "2",
            "--real",
            "--yes",
        ]
    )

    assert exit_code == 0
    assert len(captured["questions"]) == 2
    assert captured["planned_calls"] == 6
    assert captured["max_total_calls"] == 24
    assert "Default --real call budget: 24 calls" in capsys.readouterr().out


def test_cli_can_disable_zai_thinking(
    benchmark_path, tmp_path, monkeypatch
):
    captured = {}

    def fake_run_benchmark_file(
        benchmark_path,
        output_path,
        models=None,
        client=None,
        *,
        questions=None,
        max_total_calls=None,
        stats=None,
    ):
        captured["models"] = models
        stats.calls_made = 0
        return [], Path(output_path)

    monkeypatch.setattr(
        "src.benchmark.runner.run_benchmark_file",
        fake_run_benchmark_file,
    )

    exit_code = main(
        [
            "--benchmark",
            str(benchmark_path),
            "--output",
            str(tmp_path / "responses.json"),
            "--models",
            "zai",
            "--limit",
            "1",
            "--real",
            "--yes",
            "--zai-thinking-disabled",
        ]
    )

    assert exit_code == 0
    assert captured["models"][0].extra_body == {
        "thinking": {"type": "disabled"}
    }


def test_cli_real_run_uses_resume_path(
    benchmark_path, tmp_path, monkeypatch, capsys
):
    output_path = tmp_path / "responses.json"
    calls = []

    def fake_run_benchmark_file(
        benchmark_path,
        output_path,
        models=None,
        client=None,
        *,
        questions=None,
        max_total_calls=None,
        stats=None,
    ):
        calls.append(
            {
                "benchmark_path": Path(benchmark_path),
                "output_path": Path(output_path),
                "models": models,
                "questions": questions,
                "max_total_calls": max_total_calls,
                "stats": stats,
            }
        )
        if stats is not None:
            stats.calls_made = 1
        records = [
            {
                "question_id": "q001",
                "model": "groq",
                "response": "OK",
                "latency_s": 0.1,
                "input_tokens": 1,
                "output_tokens": 1,
                "cost_usd": 0.0,
                "status": "success",
                "params": {},
            }
        ]
        save_results(records, output_path)
        return records, Path(output_path)

    monkeypatch.setattr(
        "src.benchmark.runner.run_benchmark_file",
        fake_run_benchmark_file,
    )

    exit_code = main(
        [
            "--benchmark",
            str(benchmark_path),
            "--output",
            str(output_path),
            "--models",
            "groq",
            "--limit",
            "2",
            "--real",
            "--yes",
            "--max-calls",
            "3",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert len(calls) == 1
    assert calls[0]["output_path"] == output_path
    assert calls[0]["max_total_calls"] == 3
    assert "Saved 1 records to" in captured.out

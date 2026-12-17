"""Tests for the real judge-run script."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import run_judge_real
from scripts.run_judge_real import (
    BudgetedJudgeClient,
    BudgetExceeded,
    FakeJudge,
    JudgeAuthError,
    RateLimitStopped,
    _chunk_complete,
    _chunk_path,
    _classify_429,
    _extract_retry_after,
    _parse_duration,
    _planned_calls,
    _summary,
    _write_subset,
    main,
    prepare_subset,
    redact,
    run_pipeline,
)
from src.judge.evaluator import JudgeClient, JudgeConfig

MODELS = ("a", "b", "c")


class HttpError(Exception):
    def __init__(
        self,
        code: int,
        message: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = code
        self.headers = headers or {}
        super().__init__(message or f"HTTP {code}")


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class CountingJudge(JudgeClient):
    model = "fake"

    def __init__(self, error: Exception | None = None) -> None:
        self.calls = 0
        self.error = error

    def complete(self, prompt: str, **params):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return FakeJudge().complete(prompt, **params)


class FailIfCalled(JudgeClient):
    model = "fake"

    def complete(self, prompt: str, **params):
        raise AssertionError("completed chunk was called again")


def write_fixture(
    tmp_path: Path,
    count: int = 12,
    *,
    languages: tuple[str, ...] = ("en", "fr"),
    open_ended: int = 2,
) -> tuple[Path, Path]:
    questions = []
    responses = []
    for index in range(count):
        question_id = f"q{index + 1:03d}"
        language = languages[index % len(languages)]
        question_type = "open_ended" if index < open_ended else "multiple_choice"
        question = {
            "question_id": question_id,
            "question": f"Question {question_id} ?",
            "reference_answer": f"Reference {question_id}",
            "language": language,
            "question_type": question_type,
            "category": "test",
            "difficulty": "easy",
        }
        if question_type == "multiple_choice":
            question["choices"] = ["A", "B", "C", "D"]
            question["correct_choice_index"] = 0
        questions.append(question)
        for model in MODELS:
            responses.append(
                {
                    "question_id": question_id,
                    "model": model,
                    "response": f"Answer {question_id} from {model}",
                    "status": "success",
                }
            )
    questions_path = tmp_path / "questions.json"
    responses_path = tmp_path / "responses.json"
    questions_path.write_text(json.dumps(questions), encoding="utf-8")
    responses_path.write_text(json.dumps(responses), encoding="utf-8")
    return responses_path, questions_path


def test_prepare_subset_requires_all_models_success_and_non_empty(tmp_path: Path) -> None:
    responses_path, questions_path = write_fixture(tmp_path, count=3, open_ended=1)
    records = json.loads(responses_path.read_text(encoding="utf-8"))
    for record in records:
        if record["question_id"] == "q002" and record["model"] == "b":
            record["status"] = "error"
        if record["question_id"] == "q003" and record["model"] == "c":
            record["response"] = "   "
    responses_path.write_text(json.dumps(records), encoding="utf-8")

    subset = prepare_subset(responses_path, questions_path, n=20, seed=42)

    assert subset["eligible"] == ["q001"]
    assert subset["selected"] == ["q001"]


def test_prepare_subset_is_deterministic_balanced_and_includes_open_ended(
    tmp_path: Path,
) -> None:
    responses_path, questions_path = write_fixture(tmp_path, count=30, open_ended=4)

    first = prepare_subset(responses_path, questions_path, n=20, seed=42)
    second = prepare_subset(responses_path, questions_path, n=20, seed=42)

    assert first["selected"] == second["selected"]
    assert len(first["selected"]) == 20
    languages = [
        first["questions_map"][question_id]["language"]
        for question_id in first["selected"]
    ]
    assert languages.count("en") == 10
    assert languages.count("fr") == 10
    assert any(
        first["questions_map"][question_id]["question_type"] == "open_ended"
        for question_id in first["selected"]
    )


def test_planned_calls_match_steps(tmp_path: Path) -> None:
    responses_path, questions_path = write_fixture(tmp_path)
    subset = prepare_subset(responses_path, questions_path, n=12, seed=42)

    assert _planned_calls(subset["selected"], subset["models"], ["score"]) == (36, 0, 36)
    assert _planned_calls(
        subset["selected"], subset["models"], ["score", "pairwise", "rank"]
    ) == (36, 72, 108)


def test_dry_run_prints_exact_plan_and_makes_no_network_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    responses_path, questions_path = write_fixture(tmp_path)
    out_dir = tmp_path / "out"

    code = main(
        [
            "--responses",
            str(responses_path),
            "--questions",
            str(questions_path),
            "--n",
            "12",
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ]
    )

    captured = capsys.readouterr().out
    assert code == 0
    assert "Planned calls: 108" in captured
    assert "Min interval: 0s" in captured
    assert "Estimated duration: 108 x 0s = 0.0s (0.0 min)" in captured
    assert "Calls made: 108 / planned 108 / 429 waits: 0" in captured
    assert "Dry run complete; no API call was made." in captured
    assert not out_dir.exists()


def test_plan_only_requires_real_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    responses_path, questions_path = write_fixture(tmp_path)

    code = main(
        [
            "--responses",
            str(responses_path),
            "--questions",
            str(questions_path),
            "--n",
            "12",
            "--out-dir",
            str(tmp_path / "out"),
        ]
    )

    assert code == 2
    assert "Plan only. Pass --real" in capsys.readouterr().out


def test_budget_keeps_incomplete_chunk_and_resume_finishes(tmp_path: Path) -> None:
    responses_path, questions_path = write_fixture(tmp_path)
    subset = prepare_subset(responses_path, questions_path, n=12, seed=42)
    config = JudgeConfig(model="fake", max_retries=0)
    out_dir = tmp_path / "out"

    first = BudgetedJudgeClient(
        CountingJudge(), max_calls=3, min_interval_s=0
    )
    run_pipeline(
        subset,
        out_dir,
        first,
        first,
        config,
        steps=["score"],
        planned_calls=36,
    )

    assert first.calls == 3
    assert first.exceeded
    evaluation_chunk = _chunk_path(out_dir, "evaluations", 1)
    assert evaluation_chunk.is_file()
    assert not _chunk_complete(
        evaluation_chunk, subset["selected"][:5], step="score", models=subset["models"]
    )
    assert not (out_dir / "evaluations" / "evaluations_judge_subset.json").exists()

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert [entry["question_id"] for entry in manifest["selected"]] == subset["selected"]

    second = BudgetedJudgeClient(
        CountingJudge(), max_calls=36, min_interval_s=0
    )
    run_pipeline(
        subset,
        out_dir,
        second,
        second,
        config,
        steps=["score"],
        planned_calls=36,
    )

    assert second.calls == 33
    merged = json.loads(
        (out_dir / "evaluations" / "evaluations_judge_subset.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(merged) == 36
    assert {record["status"] for record in merged} == {"success"}


def test_pairwise_resume_skips_completed_questions(tmp_path: Path) -> None:
    responses_path, questions_path = write_fixture(tmp_path)
    subset = prepare_subset(responses_path, questions_path, n=12, seed=42)
    config = JudgeConfig(model="fake", max_retries=0)
    out_dir = tmp_path / "out"

    first = BudgetedJudgeClient(CountingJudge(), max_calls=6, min_interval_s=0)
    run_pipeline(
        subset,
        out_dir,
        first,
        first,
        config,
        steps=["pairwise"],
        planned_calls=72,
    )

    assert first.calls == 6
    assert first.exceeded
    chunk = json.loads(
        _chunk_path(out_dir, "pairwise", 1).read_text(encoding="utf-8")
    )
    first_question = subset["selected"][0]
    assert {record["question_id"] for record in chunk} == {
        first_question,
        subset["selected"][1],
    }
    assert all(
        record["status"] == "success"
        for record in chunk
        if record["question_id"] == first_question
    )

    second = BudgetedJudgeClient(CountingJudge(), max_calls=72, min_interval_s=0)
    run_pipeline(
        subset,
        out_dir,
        second,
        second,
        config,
        steps=["pairwise"],
        planned_calls=72,
    )

    assert second.calls == 66
    merged = json.loads(
        (out_dir / "pairwise" / "pairwise_judge_subset.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(merged) == 72
    assert {record["status"] for record in merged} == {"success"}


def test_completed_chunks_are_skipped_on_resume(tmp_path: Path) -> None:
    responses_path, questions_path = write_fixture(tmp_path)
    subset = prepare_subset(responses_path, questions_path, n=12, seed=42)
    config = JudgeConfig(model="fake", max_retries=0)
    out_dir = tmp_path / "out"

    first = BudgetedJudgeClient(CountingJudge(), max_calls=36, min_interval_s=0)
    run_pipeline(
        subset,
        out_dir,
        first,
        first,
        config,
        steps=["score"],
        planned_calls=36,
    )
    assert first.calls == 36

    second = BudgetedJudgeClient(FailIfCalled(), max_calls=36, min_interval_s=0)
    run_pipeline(
        subset,
        out_dir,
        second,
        second,
        config,
        steps=["score"],
        planned_calls=36,
    )

    assert second.calls == 0
    assert (out_dir / "evaluations" / "evaluations_judge_subset.json").is_file()


def test_429_waits_are_bounded_and_do_not_consume_budget() -> None:
    clock = FakeClock()
    inner = CountingJudge(HttpError(429))
    client = BudgetedJudgeClient(
        inner,
        max_calls=10,
        min_interval_s=0,
        max_429_waits=3,
        sleep=clock.sleep,
        clock=clock,
    )

    with pytest.raises(RateLimitStopped) as info:
        client.complete("prompt")

    assert "rate-limit wait cap reached (3/3 waits)" in str(info.value)
    assert clock.sleeps == [5, 15, 45]
    assert client.waits == 3
    assert client.calls == 0
    assert client.rate_limit_stopped
    assert client.stopped


@pytest.mark.parametrize("code", [401, 402, 403])
def test_auth_error_fails_fast_and_blocks_further_calls(code: int) -> None:
    inner = CountingJudge(HttpError(code))
    client = BudgetedJudgeClient(inner, max_calls=10, min_interval_s=0)

    with pytest.raises(JudgeAuthError):
        client.complete("prompt")
    with pytest.raises(JudgeAuthError):
        client.complete("prompt")

    assert inner.calls == 1
    assert client.waits == 0
    assert client.fatal_error is not None


def test_redact_masks_common_secret_patterns() -> None:
    text = redact("api_key=abc123 Bearer xyz gsk_abcdefghijklmnop")

    assert "abc123" not in text
    assert "xyz" not in text
    assert "gsk_" not in text
    assert "***" in text


class FakeRealJudge(JudgeClient):
    model = "fake-real"

    def __init__(self, *args, **kwargs) -> None:
        pass

    def complete(self, prompt: str, **params):
        return FakeJudge().complete(prompt, **params)


def test_real_run_requires_typed_run_confirmation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    responses_path, questions_path = write_fixture(tmp_path)
    out_dir = tmp_path / "out"
    monkeypatch.setenv("JUDGE_MODEL", "fake-real")
    monkeypatch.setattr(run_judge_real, "LiteLLMJudgeClient", FakeRealJudge)
    monkeypatch.setattr("builtins.input", lambda *_: "yes")

    code = main(
        [
            "--responses",
            str(responses_path),
            "--questions",
            str(questions_path),
            "--n",
            "12",
            "--out-dir",
            str(out_dir),
            "--steps",
            "score",
            "--real",
        ]
    )

    assert code == 1
    assert "Aborted." in capsys.readouterr().out
    assert not out_dir.exists()


def test_real_run_proceeds_after_typed_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses_path, questions_path = write_fixture(tmp_path)
    out_dir = tmp_path / "out"
    monkeypatch.setenv("JUDGE_MODEL", "fake-real")
    monkeypatch.setattr(run_judge_real, "LiteLLMJudgeClient", FakeRealJudge)
    monkeypatch.setattr("builtins.input", lambda *_: "run")

    real_budget = run_judge_real.BudgetedJudgeClient
    captured: dict[str, float] = {}

    def fast_budget(
        inner,
        *,
        max_calls,
        min_interval_s=0.0,
        max_429_waits=20,
        **kwargs,
    ):
        captured["min_interval_s"] = min_interval_s
        captured["max_429_waits"] = max_429_waits
        return real_budget(
            inner,
            max_calls=max_calls,
            min_interval_s=0,
            max_429_waits=max_429_waits,
            sleep=lambda _: None,
            clock=lambda: 0.0,
            **kwargs,
        )

    monkeypatch.setattr(run_judge_real, "BudgetedJudgeClient", fast_budget)

    code = main(
        [
            "--responses",
            str(responses_path),
            "--questions",
            str(questions_path),
            "--n",
            "12",
            "--out-dir",
            str(out_dir),
            "--steps",
            "score",
            "--real",
        ]
    )

    assert code == 0
    assert (out_dir / "evaluations" / "evaluations_judge_subset.json").is_file()
    assert captured["min_interval_s"] == 13.0
    assert captured["max_429_waits"] == 20


def test_budget_exceeded_stops_calls() -> None:
    inner = CountingJudge()
    client = BudgetedJudgeClient(inner, max_calls=1, min_interval_s=0)

    assert client.complete("prompt") == FakeJudge().complete("prompt")
    with pytest.raises(BudgetExceeded):
        client.complete("prompt")

    assert inner.calls == 1
    assert client.exceeded


def test_min_interval_is_applied_between_calls() -> None:
    clock = FakeClock()
    inner = CountingJudge()
    client = BudgetedJudgeClient(
        inner,
        max_calls=3,
        min_interval_s=13,
        sleep=clock.sleep,
        clock=clock,
    )

    client.complete("prompt")
    client.complete("prompt")
    client.complete("prompt")

    assert clock.sleeps == [13.0, 13.0]
    assert inner.calls == 3
    assert client.calls == 3


def test_429_wait_does_not_consume_budget() -> None:
    class OnceThenOk(JudgeClient):
        model = "fake"

        def __init__(self) -> None:
            self.calls = 0

        def complete(self, prompt: str, **params):
            self.calls += 1
            if self.calls == 1:
                raise HttpError(429, "rate limit, retry after 0s")
            return FakeJudge().complete(prompt, **params)

    clock = FakeClock()
    inner = OnceThenOk()
    client = BudgetedJudgeClient(
        inner,
        max_calls=1,
        min_interval_s=0,
        sleep=clock.sleep,
        clock=clock,
    )

    assert client.complete("prompt") == FakeJudge().complete("prompt")
    assert inner.calls == 2
    assert client.waits == 1
    assert client.calls == 1
    assert not client.exceeded


def test_retry_after_header_is_respected() -> None:
    clock = FakeClock()
    inner = CountingJudge(HttpError(429, headers={"Retry-After": "7"}))
    client = BudgetedJudgeClient(
        inner,
        max_calls=10,
        min_interval_s=0,
        max_429_waits=1,
        sleep=clock.sleep,
        clock=clock,
    )

    with pytest.raises(RateLimitStopped):
        client.complete("prompt")

    assert clock.sleeps == [7.0]


def test_retry_after_message_is_respected() -> None:
    clock = FakeClock()
    inner = CountingJudge(HttpError(429, "Please try again in 12.5s"))
    client = BudgetedJudgeClient(
        inner,
        max_calls=10,
        min_interval_s=0,
        max_429_waits=1,
        sleep=clock.sleep,
        clock=clock,
    )

    with pytest.raises(RateLimitStopped):
        client.complete("prompt")

    assert clock.sleeps == [12.5]


@pytest.mark.parametrize(
    ("message", "label"),
    [
        ("rate limit: tokens per day exceeded", "tokens per day"),
        ("rate limit: requests per day exceeded", "requests per day"),
        ("quota exceeded, per day", "unknown limit"),
    ],
)
def test_daily_limit_stops_immediately(message: str, label: str) -> None:
    clock = FakeClock()
    inner = CountingJudge(HttpError(429, message))
    client = BudgetedJudgeClient(
        inner,
        max_calls=10,
        min_interval_s=0,
        max_429_waits=5,
        sleep=clock.sleep,
        clock=clock,
    )

    with pytest.raises(RateLimitStopped) as info:
        client.complete("prompt")

    assert "daily limit reached" in str(info.value)
    assert label in str(info.value)
    assert client.daily_limit_hit
    assert client.rate_limit_stopped
    assert client.waits == 0
    assert client.calls == 0
    assert clock.sleeps == []


def test_classify_429_marks_daily_limits() -> None:
    assert _classify_429(HttpError(429, "tokens per day")) == ("tokens per day", True)
    assert _classify_429(HttpError(429, "requests per minute")) == (
        "requests per minute",
        False,
    )
    assert _classify_429(HttpError(429)) == ("unknown limit", False)


def test_parse_duration_and_retry_after_helpers() -> None:
    assert _parse_duration("12.5s") == 12.5
    assert _parse_duration("1m2s") == 62.0
    assert _parse_duration("250ms") == 0.25
    assert _parse_duration("7") == 7.0
    assert _extract_retry_after(HttpError(429, "retry-after: 9s")) == 9.0
    assert (
        _extract_retry_after(HttpError(429, headers={"x-ratelimit-reset-tokens": "3s"}))
        == 3.0
    )


def test_summary_reports_step_counts_and_redacts_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "out"
    evaluations = [
        {"question_id": "q001", "model": "a", "status": "success"},
        {
            "question_id": "q001",
            "model": "b",
            "status": "error",
            "error": "api_key=SECRETVALUE 429",
        },
    ]
    path = out_dir / "evaluations" / "evaluations_judge_subset.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(evaluations), encoding="utf-8")

    budget = BudgetedJudgeClient(CountingJudge(), max_calls=5, min_interval_s=0)
    _summary(out_dir, budget, planned_calls=5, steps=["score", "pairwise", "rank"])

    captured = capsys.readouterr().out
    assert "Calls made: 0 / planned 5 / 429 waits: 0" in captured
    assert "Score: success=1 skipped=0 error=1 (records=2)" in captured
    assert "Pairwise: not run (no records)" in captured
    assert "Rank: not available (ranking was not produced)" in captured
    assert "SECRETVALUE" not in captured


def test_resume_after_rate_limit_stop_does_not_repeat_successes(
    tmp_path: Path,
) -> None:
    responses_path, questions_path = write_fixture(tmp_path)
    subset = prepare_subset(responses_path, questions_path, n=12, seed=42)
    config = JudgeConfig(model="fake", max_retries=0)
    out_dir = tmp_path / "out"

    class SucceedsThen429(JudgeClient):
        model = "fake"

        def __init__(self, successes: int) -> None:
            self.successes = successes
            self.calls = 0

        def complete(self, prompt: str, **params):
            self.calls += 1
            if self.successes > 0:
                self.successes -= 1
                return FakeJudge().complete(prompt, **params)
            raise HttpError(429)

    first = BudgetedJudgeClient(
        SucceedsThen429(3),
        max_calls=36,
        min_interval_s=0,
        max_429_waits=1,
        sleep=lambda _: None,
        clock=lambda: 0.0,
    )
    run_pipeline(
        subset,
        out_dir,
        first,
        first,
        config,
        steps=["score"],
        planned_calls=36,
    )

    assert first.rate_limit_stopped
    assert first.calls == 3
    chunk = json.loads(
        _chunk_path(out_dir, "evaluations", 1).read_text(encoding="utf-8")
    )
    assert any(record["status"] == "success" for record in chunk)
    assert any(record["status"] == "error" for record in chunk)

    second = BudgetedJudgeClient(CountingJudge(), max_calls=36, min_interval_s=0)
    run_pipeline(
        subset,
        out_dir,
        second,
        second,
        config,
        steps=["score"],
        planned_calls=36,
    )

    assert second.calls == 33
    merged = json.loads(
        (out_dir / "evaluations" / "evaluations_judge_subset.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(merged) == 36
    assert {record["status"] for record in merged} == {"success"}


def test_question_ids_selects_explicit_ids_and_records_manual_manifest(
    tmp_path: Path,
) -> None:
    responses_path, questions_path = write_fixture(tmp_path)
    subset = prepare_subset(
        responses_path,
        questions_path,
        n=12,
        seed=42,
        question_ids=["q003", "q001"],
    )

    assert subset["selected"] == ["q003", "q001"]
    assert subset["selection_rule"] == "manual"
    assert subset["seed"] is None
    assert subset["n"] == 2
    assert _planned_calls(
        subset["selected"], subset["models"], ["score", "pairwise", "rank"]
    ) == (6, 12, 18)

    out_dir = tmp_path / "out"
    config = JudgeConfig(model="fake", max_retries=0)
    _write_subset(
        subset,
        out_dir,
        steps=["score", "pairwise", "rank"],
        planned_calls=18,
        config=config,
    )
    manifest = json.loads(
        (out_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["selection_rule"] == "manual"
    assert manifest["selected_question_ids"] == ["q003", "q001"]
    assert manifest["seed"] is None
    assert [entry["question_id"] for entry in manifest["selected"]] == [
        "q003",
        "q001",
    ]


def test_seeded_selection_records_selection_rule_in_manifest(
    tmp_path: Path,
) -> None:
    responses_path, questions_path = write_fixture(tmp_path, count=30)
    subset = prepare_subset(
        responses_path, questions_path, n=20, seed=42
    )
    assert subset["selection_rule"] == "seeded random"

    out_dir = tmp_path / "out"
    config = JudgeConfig(model="fake", max_retries=0)
    _write_subset(
        subset,
        out_dir,
        steps=["score"],
        planned_calls=60,
        config=config,
    )
    manifest = json.loads(
        (out_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["selection_rule"] == "seeded random"
    assert manifest["selected_question_ids"] == subset["selected"]
    assert manifest["seed"] == 42
    assert manifest["requested_n"] == 20


def test_question_ids_rejects_ineligible_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    responses_path, questions_path = write_fixture(tmp_path)
    records = json.loads(responses_path.read_text(encoding="utf-8"))
    for record in records:
        if record["question_id"] == "q002" and record["model"] == "b":
            record["status"] = "error"
    responses_path.write_text(json.dumps(records), encoding="utf-8")

    code = main(
        [
            "--responses",
            str(responses_path),
            "--questions",
            str(questions_path),
            "--n",
            "12",
            "--out-dir",
            str(tmp_path / "out"),
            "--question-ids",
            "q001,q002",
            "--dry-run",
        ]
    )

    captured = capsys.readouterr().out
    assert code == 1
    assert (
        "ineligible question ids (not all models succeeded with "
        "non-empty answers): q002" in captured
    )
    assert not (tmp_path / "out").exists()


def test_question_ids_dry_run_prints_plan_and_overrides_n_and_seed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    responses_path, questions_path = write_fixture(tmp_path)

    code = main(
        [
            "--responses",
            str(responses_path),
            "--questions",
            str(questions_path),
            "--n",
            "12",
            "--seed",
            "42",
            "--question-ids",
            "q003,q001",
            "--out-dir",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )

    captured = capsys.readouterr().out
    assert code == 0
    assert "Selected questions: 2 (q003, q001)" in captured
    assert "Selection rule: manual" in captured
    assert "Seed: overridden by --question-ids" in captured
    assert "Planned calls: 18 (score 6 + pairwise 12)" in captured
    assert "Calls made: 18 / planned 18 / 429 waits: 0" in captured
    assert "Dry run complete; no API call was made." in captured

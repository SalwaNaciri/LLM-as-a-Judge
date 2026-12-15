"""Unit tests for the automated benchmark runner (Issue #7)."""

from __future__ import annotations

import json

import pytest
from litellm.exceptions import PaymentRequiredError, RateLimitError, Timeout

from src.benchmark.runner import (
    RunnerStats,
    RunnerStopped,
    build_prompt_messages,
    load_benchmark,
    load_results,
    run_benchmark,
    run_benchmark_file,
    save_results,
)
from src.models.candidate_models import CandidateModel, list_candidate_models
from src.models.llm_client import LLMClientError, LLMResponse


class FakeClient:
    """Fake LLM client that records calls and returns a fixed response."""

    def __init__(self, response: LLMResponse | None = None):
        self.calls: list[dict] = []
        self.response = response or LLMResponse(
            model="fake/model",
            content="OK",
            latency_seconds=0.12,
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.001,
        )

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return LLMResponse(
            model=kwargs["model"],
            content=self.response.content,
            latency_seconds=self.response.latency_seconds,
            prompt_tokens=self.response.prompt_tokens,
            completion_tokens=self.response.completion_tokens,
            total_tokens=self.response.total_tokens,
            cost_usd=self.response.cost_usd,
        )


class SequenceClient:
    """Fake client that returns a predefined sequence of responses."""

    def __init__(self, responses: list[LLMResponse]):
        self.responses = responses
        self.calls: list[dict] = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        return LLMResponse(
            model=kwargs["model"],
            content=response.content,
            latency_seconds=response.latency_seconds,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            total_tokens=response.total_tokens,
            cost_usd=response.cost_usd,
        )


class FailingClient:
    """Fake client that fails for a specific model id."""

    def __init__(self, failing_model: str):
        self.failing_model = failing_model
        self.calls: list[dict] = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs["model"] == self.failing_model:
            raise LLMClientError("simulated API failure")
        return LLMResponse(
            model=kwargs["model"],
            content="OK",
            latency_seconds=0.2,
            prompt_tokens=11,
            completion_tokens=7,
            total_tokens=18,
            cost_usd=0.002,
        )


@pytest.fixture
def sample_questions():
    return [
        {
            "question_id": "q001",
            "question_type": "open_ended",
            "question": "What is 2 + 2?",
        },
        {
            "question_id": "q002",
            "question_type": "multiple_choice",
            "question": "Which option is correct?",
            "choices": ["Option A", "Option B", "Option C", "Option D"],
        },
    ]


@pytest.fixture
def two_models():
    return [
        CandidateModel(
            name="Model A",
            provider="model_a",
            model_id="provider/model-a",
            api_key_env="MODEL_A_API_KEY",
            temperature=0.0,
            max_tokens=128,
        ),
        CandidateModel(
            name="Model B",
            provider="model_b",
            model_id="provider/model-b",
            api_key_env="MODEL_B_API_KEY",
            temperature=None,
            max_tokens=64,
        ),
    ]


def test_load_benchmark_valid(tmp_path, sample_questions):
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_text(
        json.dumps({"metadata": {"total_questions": 2}, "questions": sample_questions}),
        encoding="utf-8",
    )

    data = load_benchmark(benchmark_path)

    assert data["metadata"]["total_questions"] == 2
    assert len(data["questions"]) == 2
    assert data["questions"][0]["question_id"] == "q001"


def test_load_benchmark_rejects_invalid_structure(tmp_path):
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps([{"question": "missing wrapper"}]), encoding="utf-8")

    with pytest.raises(TypeError, match="JSON object"):
        load_benchmark(bad_path)


def test_load_benchmark_rejects_missing_required_field(tmp_path):
    bad_path = tmp_path / "bad_missing.json"
    bad_path.write_text(
        json.dumps({"questions": [{"question_id": "q001", "question": "Hi"}]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing required fields"):
        load_benchmark(bad_path)


def test_build_prompt_messages_open_ended():
    messages = build_prompt_messages(
        {"question_type": "open_ended", "question": "Explain RAM vs storage."}
    )

    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    assert "Explain RAM vs storage." in messages[0]["content"]
    assert "Options:" not in messages[0]["content"]


def test_build_prompt_messages_multiple_choice():
    messages = build_prompt_messages(
        {
            "question_type": "multiple_choice",
            "question": "Pick the right answer.",
            "choices": ["Alpha", "Beta", "Gamma", "Delta"],
        }
    )

    content = messages[0]["content"]
    assert "Pick the right answer." in content
    assert "A. Alpha" in content
    assert "B. Beta" in content
    assert "C. Gamma" in content
    assert "D. Delta" in content


def test_run_benchmark_executes_all_questions_and_models(sample_questions, two_models):
    client = FakeClient()

    records = run_benchmark(sample_questions, models=two_models, client=client)

    assert len(records) == 4  # 2 questions x 2 models
    assert len(client.calls) == 4
    assert {r["question_id"] for r in records} == {"q001", "q002"}
    assert {r["model"] for r in records} == {"model_a", "model_b"}
    assert all(r["status"] == "success" for r in records)


def test_run_benchmark_executes_three_configured_providers(
    sample_questions, monkeypatch
):
    for env_var in ("GROQ_API_KEY", "ZAI_API_KEY", "COHERE_API_KEY"):
        monkeypatch.setenv(env_var, "test-key")

    models = list_candidate_models()
    client = FakeClient()

    records = run_benchmark([sample_questions[0]], models=models, client=client)

    assert len(models) == 3
    assert len(records) == 3
    assert {r["model"] for r in records} == {"groq", "zai", "cohere"}
    assert all(r["status"] == "success" for r in records)
    assert all(r["response"] == "OK" for r in records)
    assert len(client.calls) == 3
    assert {call["model"] for call in client.calls} == {
        "groq/openai/gpt-oss-120b",
        "zai/glm-4.5-flash",
        "cohere/command-r7b-12-2024",
    }


def test_run_benchmark_maps_llm_response_fields(sample_questions, two_models):
    client = FakeClient(
        LLMResponse(
            model="provider/model-a",
            content="Mapped answer",
            latency_seconds=1.23,
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            cost_usd=0.0042,
        )
    )

    records = run_benchmark([sample_questions[0]], models=[two_models[0]], client=client)
    record = records[0]

    assert record["question_id"] == "q001"
    assert record["model"] == "model_a"
    assert record["response"] == "Mapped answer"
    assert record["latency_s"] == 1.23
    assert record["input_tokens"] == 100
    assert record["output_tokens"] == 50
    assert record["cost_usd"] == 0.0042
    assert record["status"] == "success"
    assert record["params"] == {
        "provider": "model_a",
        "model_name": "Model A",
        "model_id": "provider/model-a",
        "temperature": 0.0,
        "max_tokens": 128,
    }
    # ensure runner passes model config to client/generate_candidate
    assert client.calls[0]["model"] == "provider/model-a"
    assert client.calls[0]["max_tokens"] == 128
    assert client.calls[0]["temperature"] == 0.0
    assert client.calls[0]["timeout"] == 60.0


def test_run_benchmark_retries_empty_response_with_larger_budget(
    sample_questions, two_models
):
    client = SequenceClient(
        [
            LLMResponse(
                model="provider/model-a",
                content="",
                latency_seconds=0.5,
                prompt_tokens=10,
                completion_tokens=128,
                total_tokens=138,
                cost_usd=0.0001,
            ),
            LLMResponse(
                model="provider/model-a",
                content="Recovered answer",
                latency_seconds=0.7,
                prompt_tokens=10,
                completion_tokens=20,
                total_tokens=30,
                cost_usd=0.0002,
            ),
        ]
    )

    records = run_benchmark(
        [sample_questions[0]],
        models=[two_models[0]],
        client=client,
    )
    record = records[0]

    assert record["status"] == "success"
    assert record["response"] == "Recovered answer"
    assert record["latency_s"] == pytest.approx(1.2)
    assert record["input_tokens"] == 20
    assert record["output_tokens"] == 148
    assert record["cost_usd"] == pytest.approx(0.0003)
    assert len(client.calls) == 2
    assert client.calls[0]["max_tokens"] == 128
    assert client.calls[1]["max_tokens"] == 512


def test_run_benchmark_marks_persistent_empty_response_as_error(
    sample_questions, two_models
):
    empty = LLMResponse(
        model="provider/model-a",
        content="   ",
        latency_seconds=0.4,
        prompt_tokens=10,
        completion_tokens=128,
        total_tokens=138,
        cost_usd=0.0001,
    )
    client = SequenceClient([empty, empty])

    records = run_benchmark(
        [sample_questions[0]],
        models=[two_models[0]],
        client=client,
    )
    record = records[0]

    assert record["status"] == "error"
    assert record["error"] == "EmptyResponse"
    assert record["response"] == ""
    assert record["latency_s"] == pytest.approx(0.8)
    assert record["input_tokens"] == 20
    assert record["output_tokens"] == 256
    assert record["cost_usd"] == pytest.approx(0.0002)
    assert len(client.calls) == 2


def test_run_benchmark_record_keys_are_stable(sample_questions, two_models):
    client = FailingClient(failing_model="provider/model-a")

    records = run_benchmark([sample_questions[0]], models=two_models, client=client)
    by_status = {record["status"]: record for record in records}

    assert set(by_status["success"]) == {
        "question_id",
        "model",
        "response",
        "latency_s",
        "input_tokens",
        "output_tokens",
        "cost_usd",
        "status",
        "params",
    }
    assert set(by_status["error"]) == {
        "question_id",
        "model",
        "response",
        "latency_s",
        "input_tokens",
        "output_tokens",
        "cost_usd",
        "status",
        "error",
        "params",
    }


def test_run_benchmark_captures_error_and_continues(sample_questions, two_models):
    client = FailingClient(failing_model="provider/model-a")

    records = run_benchmark([sample_questions[0]], models=two_models, client=client)

    assert len(records) == 2
    by_model = {r["model"]: r for r in records}

    failed = by_model["model_a"]
    assert failed["status"] == "error"
    assert "LLMClientError" in failed["error"]
    assert failed["response"] == ""
    assert failed["latency_s"] is None
    assert failed["input_tokens"] is None

    success = by_model["model_b"]
    assert success["status"] == "success"
    assert success["response"] == "OK"
    # failing model was attempted first and batch continued
    assert len(client.calls) == 2


def test_run_benchmark_skips_success_and_retries_errors(
    sample_questions, two_models
):
    existing_records = [
        {
            "question_id": "q001",
            "model": "model_a",
            "response": "Existing answer",
            "latency_s": 0.1,
            "input_tokens": 1,
            "output_tokens": 2,
            "cost_usd": 0.0,
            "status": "success",
            "params": {},
        },
        {
            "question_id": "q001",
            "model": "model_b",
            "response": "",
            "latency_s": None,
            "input_tokens": None,
            "output_tokens": None,
            "cost_usd": None,
            "status": "error",
            "error": "Previous failure",
            "params": {},
        },
    ]
    client = FakeClient()

    records = run_benchmark(
        [sample_questions[0]],
        models=two_models,
        client=client,
        existing_records=existing_records,
    )

    assert len(client.calls) == 1
    assert client.calls[0]["model"] == "provider/model-b"
    assert len(records) == 2
    by_model = {record["model"]: record for record in records}
    assert by_model["model_a"]["response"] == "Existing answer"
    assert by_model["model_b"]["status"] == "success"
    assert by_model["model_b"]["response"] == "OK"


def test_run_benchmark_file_skips_completed_records_across_sessions(
    tmp_path, sample_questions, two_models
):
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_text(
        json.dumps({"questions": [sample_questions[0]]}),
        encoding="utf-8",
    )
    output_path = tmp_path / "responses.json"
    output_path.write_text(
        json.dumps(
            [
                {
                    "question_id": "q001",
                    "model": "model_a",
                    "response": "Already done",
                    "latency_s": 0.1,
                    "input_tokens": 1,
                    "output_tokens": 2,
                    "cost_usd": 0.0,
                    "status": "success",
                    "params": {},
                }
            ]
        ),
        encoding="utf-8",
    )
    client = FakeClient()

    records, saved_path = run_benchmark_file(
        benchmark_path,
        output_path,
        models=[two_models[0]],
        client=client,
    )

    assert saved_path == output_path
    assert client.calls == []
    assert len(records) == 1
    assert load_results(output_path)[0]["response"] == "Already done"


def test_run_benchmark_file_saves_after_each_record(
    tmp_path, sample_questions, two_models
):
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_text(
        json.dumps({"questions": sample_questions}),
        encoding="utf-8",
    )
    output_path = tmp_path / "responses.json"

    class ObservingClient:
        def __init__(self):
            self.saved_counts = []

        def generate(self, **kwargs):
            if output_path.exists():
                self.saved_counts.append(len(load_results(output_path)))
            else:
                self.saved_counts.append(0)
            return LLMResponse(
                model=kwargs["model"],
                content="OK",
                latency_seconds=0.1,
                prompt_tokens=1,
                completion_tokens=2,
                total_tokens=3,
                cost_usd=0.0,
            )

    client = ObservingClient()

    records, _ = run_benchmark_file(
        benchmark_path,
        output_path,
        models=[two_models[0]],
        client=client,
    )

    assert len(records) == 2
    assert client.saved_counts == [0, 1]
    assert len(load_results(output_path)) == 2
    assert not (tmp_path / "responses.json.tmp").exists()


def test_run_benchmark_throttles_calls_per_model(sample_questions, two_models):
    clock = {"now": 0.0}
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock["now"] += seconds

    model = CandidateModel(
        name="Throttled",
        provider="throttled",
        model_id="provider/throttled",
        api_key_env="THROTTLED_API_KEY",
        min_interval_s=3.2,
    )

    records = run_benchmark(
        sample_questions,
        models=[model],
        client=FakeClient(),
        clock=lambda: clock["now"],
        sleep=fake_sleep,
    )

    assert len(records) == 2
    assert sleeps == [pytest.approx(3.2)]


def test_run_benchmark_backs_off_on_rate_limit(sample_questions, two_models):
    class RateLimitedOnceClient:
        def __init__(self):
            self.calls = 0

        def generate(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                error = RateLimitError("slow down", "test", kwargs["model"])
                raise LLMClientError("rate limited") from error
            return LLMResponse(
                model=kwargs["model"],
                content="OK",
                latency_seconds=0.1,
                prompt_tokens=1,
                completion_tokens=2,
                total_tokens=3,
                cost_usd=0.0,
            )

    client = RateLimitedOnceClient()
    sleeps = []

    records = run_benchmark(
        [sample_questions[0]],
        models=[two_models[0]],
        client=client,
        max_retries=2,
        base_backoff_s=0.5,
        sleep=sleeps.append,
    )

    assert records[0]["status"] == "success"
    assert client.calls == 2
    assert sleeps == [pytest.approx(0.5)]


def _zai_model():
    return CandidateModel(
        name="Z.AI",
        provider="zai",
        model_id="zai/glm-4.5-flash",
        api_key_env="ZAI_API_KEY",
        max_tokens=4096,
        min_interval_s=0.0,
        timeout_s=180.0,
    )


def test_timeout_is_retried_once_for_zai(
    sample_questions, monkeypatch
):
    monkeypatch.setenv("ZAI_API_KEY", "test-key")

    class TimeoutOnceClient:
        def __init__(self):
            self.calls = []

        def generate(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                error = Timeout("timed out", kwargs["model"], "test")
                raise LLMClientError("timed out") from error
            return LLMResponse(
                model=kwargs["model"],
                content="OK",
                latency_seconds=0.1,
                prompt_tokens=1,
                completion_tokens=2,
                total_tokens=3,
                cost_usd=0.0,
            )

    client = TimeoutOnceClient()
    sleeps = []

    records = run_benchmark(
        [sample_questions[0]],
        models=[_zai_model()],
        client=client,
        base_backoff_s=0.5,
        sleep=sleeps.append,
    )

    assert records[0]["status"] == "success"
    assert len(client.calls) == 2
    assert sleeps == [pytest.approx(0.5)]
    assert client.calls[0]["timeout"] == 180.0


def test_rate_limit_retry_applies_to_zai(
    sample_questions, monkeypatch
):
    monkeypatch.setenv("ZAI_API_KEY", "test-key")

    class RateLimitedOnceClient:
        def __init__(self):
            self.calls = 0

        def generate(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                error = RateLimitError("slow down", "test", kwargs["model"])
                raise LLMClientError("rate limited") from error
            return LLMResponse(
                model=kwargs["model"],
                content="OK",
                latency_seconds=0.1,
                prompt_tokens=1,
                completion_tokens=2,
                total_tokens=3,
                cost_usd=0.0,
            )

    client = RateLimitedOnceClient()
    sleeps = []

    records = run_benchmark(
        [sample_questions[0]],
        models=[_zai_model()],
        client=client,
        base_backoff_s=0.5,
        sleep=sleeps.append,
    )

    assert records[0]["status"] == "success"
    assert client.calls == 2
    assert sleeps == [pytest.approx(0.5)]


def test_persistent_timeout_is_retried_at_most_once(
    sample_questions, monkeypatch
):
    monkeypatch.setenv("ZAI_API_KEY", "test-key")

    class AlwaysTimeoutClient:
        def __init__(self):
            self.calls = 0

        def generate(self, **kwargs):
            self.calls += 1
            error = Timeout("timed out", kwargs["model"], "test")
            raise LLMClientError("timed out") from error

    client = AlwaysTimeoutClient()
    sleeps = []

    records = run_benchmark(
        [sample_questions[0]],
        models=[_zai_model()],
        client=client,
        max_retries=3,
        base_backoff_s=0.5,
        sleep=sleeps.append,
    )

    assert records[0]["status"] == "error"
    assert "timed out" in records[0]["error"]
    assert client.calls == 2
    assert sleeps == [pytest.approx(0.5)]


def test_run_benchmark_fails_fast_on_payment_required(
    sample_questions, two_models
):
    class PaymentRequiredClient:
        def __init__(self):
            self.calls = 0

        def generate(self, **kwargs):
            self.calls += 1
            error = PaymentRequiredError(
                "payment required",
                kwargs["model"],
                "test",
            )
            raise LLMClientError("payment required") from error

    client = PaymentRequiredClient()

    with pytest.raises(RunnerStopped, match="Fatal API error"):
        run_benchmark(
            [sample_questions[0]],
            models=[two_models[0]],
            client=client,
        )

    assert client.calls == 1


def test_run_benchmark_stops_at_global_call_budget(
    sample_questions, two_models
):
    saved_lengths = []

    with pytest.raises(RunnerStopped, match="Global call budget"):
        run_benchmark(
            sample_questions,
            models=[two_models[0]],
            client=FakeClient(),
            max_total_calls=1,
            on_record=lambda records: saved_lengths.append(len(records)),
        )

    assert saved_lengths == [1]


def test_run_benchmark_counts_calls_made(sample_questions, two_models):
    stats = RunnerStats()

    run_benchmark(
        sample_questions,
        models=[two_models[0]],
        client=FakeClient(),
        stats=stats,
    )

    assert stats.calls_made == 2


def test_retry_attempt_counts_against_global_budget(sample_questions, two_models):
    class RateLimitedOnceClient:
        def __init__(self):
            self.calls = 0

        def generate(self, **kwargs):
            self.calls += 1
            error = RateLimitError("slow down", "test", kwargs["model"])
            raise LLMClientError("rate limited") from error

    client = RateLimitedOnceClient()
    stats = RunnerStats()

    with pytest.raises(RunnerStopped, match="Global call budget"):
        run_benchmark(
            [sample_questions[0]],
            models=[two_models[0]],
            client=client,
            max_total_calls=1,
            max_retries=1,
            sleep=lambda _: None,
            stats=stats,
        )

    assert client.calls == 1
    assert stats.calls_made == 1


def test_run_benchmark_stops_at_model_call_budget(sample_questions):
    limited_model = CandidateModel(
        name="Limited",
        provider="limited",
        model_id="provider/limited",
        api_key_env="LIMITED_API_KEY",
        max_calls=1,
    )

    with pytest.raises(RunnerStopped, match="model 'limited'"):
        run_benchmark(
            sample_questions,
            models=[limited_model],
            client=FakeClient(),
        )


def test_save_results_creates_parent_and_writes_json(tmp_path, sample_questions, two_models):
    class OneFailClient:
        def __init__(self):
            self.calls = []

        def generate(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs["model"] == "provider/model-b":
                raise LLMClientError("simulated failure")
            return LLMResponse(
                model=kwargs["model"],
                content="OK",
                latency_seconds=0.1,
                prompt_tokens=1,
                completion_tokens=2,
                total_tokens=3,
                cost_usd=0.001,
            )

    records = run_benchmark([sample_questions[0]], models=two_models, client=OneFailClient())

    out = tmp_path / "nested" / "responses.json"
    saved_path = save_results(records, out)

    assert saved_path == out
    assert out.exists()
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded == records
    assert len(loaded) == 2
    assert {r["status"] for r in loaded} == {"success", "error"}

"""Run benchmark questions against all configured candidate models."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from litellm.exceptions import (
    AuthenticationError,
    BudgetExceededError,
    PaymentRequiredError,
    PermissionDeniedError,
    RateLimitError,
)

from src.models.candidate_models import (
    CANDIDATE_MODELS,
    CandidateModel,
    list_candidate_models,
)
from src.models.candidate_runner import generate_candidate
from src.models.llm_client import LLMClient, LLMClientError, LLMResponse

DEFAULT_BENCHMARK_PATH = Path("data/benchmark/benchmark.json")
DEFAULT_RESULTS_DIR = Path("results/responses")
DEFAULT_MAX_RETRY_TOKENS = 8192


class EmptyResponseError(LLMClientError):
    """Raised when a model still returns empty content after one retry."""

    def __init__(self, response: LLMResponse):
        super().__init__("The model returned empty content after retry.")
        self.response = response


class RunnerStopped(Exception):
    """Raised when a fatal API error or a call budget stops the run."""


class CallBudget:
    """Track and enforce global and per-model API call budgets."""

    def __init__(
        self,
        max_total_calls: int | None = None,
        per_model: dict[str, int | None] | None = None,
    ):
        self.max_total_calls = max_total_calls
        self.per_model = dict(per_model or {})
        self.total_calls = 0
        self.calls_by_model: dict[str, int] = {}

    def check(self, provider: str) -> None:
        if (
            self.max_total_calls is not None
            and self.total_calls >= self.max_total_calls
        ):
            raise RunnerStopped(
                f"Global call budget exhausted ({self.total_calls}/"
                f"{self.max_total_calls} calls)."
            )

        model_limit = self.per_model.get(provider)
        model_calls = self.calls_by_model.get(provider, 0)
        if model_limit is not None and model_calls >= model_limit:
            raise RunnerStopped(
                f"Call budget exhausted for model '{provider}' "
                f"({model_calls}/{model_limit} calls)."
            )

    def record(self, provider: str) -> None:
        self.total_calls += 1
        self.calls_by_model[provider] = self.calls_by_model.get(provider, 0) + 1


class ModelThrottle:
    """Enforce a minimum interval between calls to the same model."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.clock = clock
        self.sleep = sleep
        self.last_call_at: dict[str, float] = {}

    def wait(self, provider: str, min_interval_s: float) -> None:
        if min_interval_s <= 0:
            return

        now = self.clock()
        last_call_at = self.last_call_at.get(provider)

        if last_call_at is not None:
            remaining = min_interval_s - (now - last_call_at)
            if remaining > 0:
                self.sleep(remaining)
                now = self.clock()

        self.last_call_at[provider] = now


@dataclass
class RunnerPolicy:
    throttle: ModelThrottle
    budget: CallBudget
    max_retries: int = 3
    base_backoff_s: float = 1.0
    sleep: Callable[[float], None] = time.sleep


FATAL_API_ERRORS = (
    AuthenticationError,
    PaymentRequiredError,
    PermissionDeniedError,
    BudgetExceededError,
)


def _iter_exception_chain(error: BaseException):
    seen: set[int] = set()
    current: BaseException | None = error

    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _caused_by(error: BaseException, error_types: tuple[type[BaseException], ...]) -> bool:
    return any(
        isinstance(link, error_types) for link in _iter_exception_chain(error)
    )


def _sum_optional(values: list[int | float | None]) -> int | float | None:
    present = [value for value in values if value is not None]
    return sum(present) if present else None


def _merge_responses(responses: list[LLMResponse]) -> LLMResponse:
    last = responses[-1]
    return LLMResponse(
        model=last.model,
        content=last.content,
        latency_seconds=sum(response.latency_seconds for response in responses),
        prompt_tokens=_sum_optional(
            [response.prompt_tokens for response in responses]
        ),
        completion_tokens=_sum_optional(
            [response.completion_tokens for response in responses]
        ),
        total_tokens=_sum_optional(
            [response.total_tokens for response in responses]
        ),
        cost_usd=_sum_optional([response.cost_usd for response in responses]),
    )


def load_benchmark(path: str | Path = DEFAULT_BENCHMARK_PATH) -> dict[str, Any]:
    """Load and minimally validate a benchmark JSON file."""

    benchmark_path = Path(path)
    with open(benchmark_path, encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise TypeError("Benchmark file must contain a JSON object.")

    questions = data.get("questions")
    if not isinstance(questions, list):
        raise TypeError("Benchmark file must contain a 'questions' list.")

    for index, question in enumerate(questions, start=1):
        if not isinstance(question, dict):
            raise TypeError(f"Question #{index} must be a JSON object.")

        missing = [
            key
            for key in ("question_id", "question_type", "question")
            if key not in question
        ]
        if missing:
            raise ValueError(
                f"Question #{index} is missing required fields: {missing}."
            )

        question_type = question.get("question_type")
        if question_type not in {"open_ended", "multiple_choice"}:
            raise ValueError(
                f"Question #{index} has unsupported question_type: {question_type!r}."
            )

        if question_type == "multiple_choice":
            choices = question.get("choices")
            if not isinstance(choices, list) or len(choices) != 4:
                raise ValueError(
                    f"Question #{index} must contain exactly 4 choices."
                )

    return data


def build_prompt_messages(question: dict[str, Any]) -> list[dict[str, str]]:
    """Build LiteLLM chat messages for a benchmark question."""

    question_type = question.get("question_type")
    question_text = str(question.get("question", "")).strip()

    if question_type == "open_ended":
        prompt = (
            "Answer the following question clearly and accurately.\n\n"
            f"Question:\n{question_text}"
        )
        return [{"role": "user", "content": prompt}]

    if question_type == "multiple_choice":
        choices = question.get("choices") or []
        labels = ("A", "B", "C", "D")
        option_lines = [
            f"{label}. {choice}" for label, choice in zip(labels, choices)
        ]
        prompt = (
            "Answer the following multiple-choice question. "
            "Choose the single best option and explain briefly why it is correct.\n\n"
            f"Question:\n{question_text}\n\n"
            "Options:\n"
            + "\n".join(option_lines)
        )
        return [{"role": "user", "content": prompt}]

    raise ValueError(f"Unsupported question_type: {question_type!r}")


def _model_params(model: CandidateModel) -> dict[str, Any]:
    """Return reproducibility/traceability parameters for a model run."""

    return {
        "provider": model.provider,
        "model_name": model.name,
        "model_id": model.model_id,
        "temperature": model.temperature,
        "max_tokens": model.max_tokens,
    }


def _response_to_record(
    question: dict[str, Any],
    model: CandidateModel,
    response: LLMResponse,
) -> dict[str, Any]:
    """Map a successful LLMResponse to the benchmark result schema."""

    return {
        "question_id": question.get("question_id"),
        "model": model.provider,
        "response": response.content,
        "latency_s": response.latency_seconds,
        "input_tokens": response.prompt_tokens,
        "output_tokens": response.completion_tokens,
        "cost_usd": response.cost_usd,
        "status": "success",
        "params": _model_params(model),
    }


def _error_to_record(
    question: dict[str, Any],
    model: CandidateModel,
    error: Exception,
) -> dict[str, Any]:
    """Map a failed model execution to the benchmark result schema."""

    response = getattr(error, "response", None)

    return {
        "question_id": question.get("question_id"),
        "model": model.provider,
        "response": "",
        "latency_s": response.latency_seconds if response is not None else None,
        "input_tokens": response.prompt_tokens if response is not None else None,
        "output_tokens": (
            response.completion_tokens if response is not None else None
        ),
        "cost_usd": response.cost_usd if response is not None else None,
        "status": "error",
        "error": f"{type(error).__name__}: {error}",
        "params": _model_params(model),
    }


def _generate_once(
    model: CandidateModel,
    messages: list[dict[str, str]],
    client: LLMClient | None,
    max_tokens: int,
    num_retries: int = 2,
) -> LLMResponse:
    """Generate one response for a model config."""

    if model.provider in CANDIDATE_MODELS:
        return generate_candidate(
            model.provider,
            messages,
            client=client,
            max_tokens=max_tokens,
            num_retries=num_retries,
        )

    if client is None:
        raise ValueError(
            f"Unknown provider '{model.provider}' and no client was provided."
        )

    return client.generate(
        model=model.model_id,
        messages=messages,
        temperature=model.temperature,
        max_tokens=max_tokens,
        timeout=getattr(model, "timeout", 60.0),
        num_retries=num_retries,
    )


def _call_with_policy(
    model: CandidateModel,
    messages: list[dict[str, str]],
    client: LLMClient | None,
    max_tokens: int,
    policy: RunnerPolicy,
) -> LLMResponse:
    """Call a model with throttling, retry, and budget policies."""

    rate_limit_attempt = 0

    while True:
        policy.budget.check(model.provider)
        policy.throttle.wait(model.provider, model.min_interval_s)
        policy.budget.record(model.provider)

        try:
            return _generate_once(
                model,
                messages,
                client,
                max_tokens,
                num_retries=0,
            )
        except LLMClientError as exc:
            if _caused_by(exc, FATAL_API_ERRORS):
                raise RunnerStopped(
                    f"Fatal API error for model '{model.provider}': {exc}"
                ) from exc

            if (
                _caused_by(exc, (RateLimitError,))
                and rate_limit_attempt < policy.max_retries
            ):
                delay = policy.base_backoff_s * (2**rate_limit_attempt)
                policy.sleep(delay)
                rate_limit_attempt += 1
                continue

            raise


def _generate_with_empty_retry(
    model: CandidateModel,
    messages: list[dict[str, str]],
    client: LLMClient | None,
    policy: RunnerPolicy,
) -> LLMResponse:
    """Generate a response, retrying once with a larger budget if empty."""

    responses = [
        _call_with_policy(
            model,
            messages,
            client,
            model.max_tokens,
            policy,
        )
    ]

    if responses[0].content.strip():
        return responses[0]

    retry_max_tokens = model.empty_retry_max_tokens
    if retry_max_tokens is None:
        retry_max_tokens = min(
            model.max_tokens * 4,
            DEFAULT_MAX_RETRY_TOKENS,
        )

    if retry_max_tokens > model.max_tokens:
        responses.append(
            _call_with_policy(
                model,
                messages,
                client,
                retry_max_tokens,
                policy,
            )
        )
        if responses[-1].content.strip():
            return _merge_responses(responses)

    raise EmptyResponseError(_merge_responses(responses))


def _record_key(record: dict[str, Any]) -> tuple[Any, Any]:
    return record.get("question_id"), record.get("model")


def run_benchmark(
    questions: list[dict[str, Any]],
    models: list[CandidateModel] | None = None,
    client: LLMClient | None = None,
    *,
    existing_records: list[dict[str, Any]] | None = None,
    on_record: Callable[[list[dict[str, Any]]], None] | None = None,
    max_total_calls: int | None = None,
    max_retries: int = 3,
    base_backoff_s: float = 1.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """Execute benchmark questions against candidate models.

    Successful existing records are preserved, while failed or missing records
    are retried. Errors are captured per question/model so the batch continues.
    """

    selected_models = list_candidate_models() if models is None else models
    llm_client = client or LLMClient()
    results = list(existing_records or [])
    completed = {
        _record_key(record)
        for record in results
        if record.get("status") == "success"
    }
    policy = RunnerPolicy(
        throttle=ModelThrottle(clock=clock, sleep=sleep),
        budget=CallBudget(
            max_total_calls=max_total_calls,
            per_model={
                model.provider: model.max_calls for model in selected_models
            },
        ),
        max_retries=max_retries,
        base_backoff_s=base_backoff_s,
        sleep=sleep,
    )

    for question in questions:
        messages = build_prompt_messages(question)
        for model in selected_models:
            key = (question.get("question_id"), model.provider)
            if key in completed:
                continue

            try:
                response = _generate_with_empty_retry(
                    model,
                    messages,
                    llm_client,
                    policy,
                )
                record = _response_to_record(question, model, response)
                completed.add(key)
            except (LLMClientError, ValueError, RuntimeError, TypeError) as exc:
                record = _error_to_record(question, model, exc)

            results = [result for result in results if _record_key(result) != key]
            results.append(record)

            if on_record is not None:
                on_record(results)

    return results


def _resolve_output_path(
    output_path: str | Path | None,
    benchmark_path: str | Path,
) -> Path:
    if output_path is not None:
        return Path(output_path)

    stem = Path(benchmark_path).stem
    return DEFAULT_RESULTS_DIR / f"{stem}_responses.json"


def load_results(path: str | Path) -> list[dict[str, Any]]:
    """Load an existing results file for resuming a benchmark run."""

    results_path = Path(path)
    if not results_path.exists():
        return []

    with open(results_path, encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, list):
        raise TypeError("Results file must contain a JSON list.")

    if not all(isinstance(record, dict) for record in data):
        raise TypeError("Every result record must be a JSON object.")

    return data


def save_results(
    records: list[dict[str, Any]],
    output_path: str | Path | None = None,
    *,
    benchmark_path: str | Path = DEFAULT_BENCHMARK_PATH,
) -> Path:
    """Atomically save benchmark run results as JSON and return the path."""

    path = _resolve_output_path(output_path, benchmark_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")

    try:
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(records, handle, ensure_ascii=False, indent=2)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return path


def run_benchmark_file(
    benchmark_path: str | Path = DEFAULT_BENCHMARK_PATH,
    output_path: str | Path | None = None,
    models: list[CandidateModel] | None = None,
    client: LLMClient | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    """Load, resume, run, and incrementally save a benchmark file."""

    benchmark = load_benchmark(benchmark_path)
    saved_path = _resolve_output_path(output_path, benchmark_path)
    existing_records = load_results(saved_path)

    def persist(records: list[dict[str, Any]]) -> None:
        save_results(records, saved_path)

    records = run_benchmark(
        benchmark["questions"],
        models=models,
        client=client,
        existing_records=existing_records,
        on_record=persist,
    )
    save_results(records, saved_path)
    return records, saved_path

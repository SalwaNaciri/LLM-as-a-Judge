"""Run benchmark questions against all configured candidate models."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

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


def _generate_with_empty_retry(
    model: CandidateModel,
    messages: list[dict[str, str]],
    client: LLMClient | None,
) -> LLMResponse:
    """Generate a response, retrying once with a larger budget if empty."""

    responses = [_generate_once(model, messages, client, model.max_tokens)]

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
            _generate_once(model, messages, client, retry_max_tokens)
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

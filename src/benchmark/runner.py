"""Run benchmark questions against all configured candidate models."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from litellm.exceptions import (
    AuthenticationError,
    BudgetExceededError,
    PaymentRequiredError,
    PermissionDeniedError,
    RateLimitError,
    Timeout,
)

from src.models.candidate_models import (
    CANDIDATE_MODELS,
    CandidateModel,
    get_candidate_model,
    list_candidate_models,
)
from src.models.candidate_runner import generate_candidate
from src.models.llm_client import LLMClient, LLMClientError, LLMResponse

DEFAULT_BENCHMARK_PATH = Path("data/benchmark/benchmark.json")
DEFAULT_RESULTS_DIR = Path("results/responses")
DEFAULT_MAX_RETRY_TOKENS = 8192
DEFAULT_MAX_ATTEMPTS_PER_PAIR = 4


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
    max_retries: int = 1
    base_backoff_s: float = 1.0
    sleep: Callable[[float], None] = time.sleep


@dataclass
class RunnerStats:
    """Observed call counts for a benchmark run."""

    planned_calls: int = 0
    calls_made: int = 0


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
    error_message = (
        "EmptyResponse"
        if isinstance(error, EmptyResponseError)
        else f"{type(error).__name__}: {error}"
    )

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
        "error": error_message,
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
            timeout=model.timeout_s,
            extra_body=model.extra_body,
        )

    if client is None:
        raise ValueError(
            f"Unknown provider '{model.provider}' and no client was provided."
        )

    request_params = {
        "model": model.model_id,
        "messages": messages,
        "temperature": model.temperature,
        "max_tokens": max_tokens,
        "timeout": model.timeout_s,
        "num_retries": num_retries,
    }
    if model.extra_body is not None:
        request_params["extra_body"] = model.extra_body

    return client.generate(**request_params)


def _call_with_policy(
    model: CandidateModel,
    messages: list[dict[str, str]],
    client: LLMClient | None,
    max_tokens: int,
    policy: RunnerPolicy,
) -> LLMResponse:
    """Call a model with throttling, retry, and budget policies."""

    transient_attempt = 0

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

            retry_limit = policy.max_retries
            if _caused_by(exc, (Timeout,)):
                retry_limit = min(retry_limit, 1)

            if (
                _caused_by(exc, (RateLimitError, Timeout))
                and transient_attempt < retry_limit
            ):
                delay = policy.base_backoff_s * (2**transient_attempt)
                policy.sleep(delay)
                transient_attempt += 1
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
    max_retries: int = 1,
    base_backoff_s: float = 1.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    stats: RunnerStats | None = None,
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

    try:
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

                results = [
                    result for result in results if _record_key(result) != key
                ]
                results.append(record)

                if on_record is not None:
                    on_record(results)
    finally:
        if stats is not None:
            stats.calls_made = policy.budget.total_calls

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


def stratified_sample(
    questions: list[dict[str, Any]],
    size: int,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select a deterministic sample balanced by language and question type."""

    if size < 0:
        raise ValueError("Sample size must be non-negative.")

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for question in questions:
        key = (
            str(question.get("language", "unknown")),
            str(question.get("question_type", "unknown")),
        )
        groups.setdefault(key, []).append(question)

    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)

    keys = sorted(groups)
    positions = {key: 0 for key in keys}
    selected: list[dict[str, Any]] = []
    target = min(size, len(questions))

    while len(selected) < target:
        progressed = False
        for key in keys:
            if len(selected) >= target:
                break
            position = positions[key]
            if position < len(groups[key]):
                selected.append(groups[key][position])
                positions[key] = position + 1
                progressed = True
        if not progressed:
            break

    manifest = {
        "seed": seed,
        "requested": size,
        "selected": len(selected),
        "strata": {
            f"{language}/{question_type}": {
                "available": len(groups[(language, question_type)]),
                "selected": positions[(language, question_type)],
            }
            for language, question_type in keys
        },
        "question_ids": [question.get("question_id") for question in selected],
    }

    return selected, manifest


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")

    try:
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def save_results(
    records: list[dict[str, Any]],
    output_path: str | Path | None = None,
    *,
    benchmark_path: str | Path = DEFAULT_BENCHMARK_PATH,
) -> Path:
    """Atomically save benchmark run results as JSON and return the path."""

    path = _resolve_output_path(output_path, benchmark_path)
    _write_json_atomic(path, records)
    return path


def run_benchmark_file(
    benchmark_path: str | Path = DEFAULT_BENCHMARK_PATH,
    output_path: str | Path | None = None,
    models: list[CandidateModel] | None = None,
    client: LLMClient | None = None,
    *,
    questions: list[dict[str, Any]] | None = None,
    max_total_calls: int | None = None,
    stats: RunnerStats | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    """Load, resume, run, and incrementally save a benchmark file.

    When ``questions`` is provided it is the exact selection used by the caller,
    so planning and execution cannot diverge.
    """

    benchmark = load_benchmark(benchmark_path)
    selected_questions = (
        benchmark["questions"] if questions is None else list(questions)
    )
    saved_path = _resolve_output_path(output_path, benchmark_path)
    existing_records = load_results(saved_path)

    def persist(records: list[dict[str, Any]]) -> None:
        save_results(records, saved_path)

    records = run_benchmark(
        selected_questions,
        models=models,
        client=client,
        existing_records=existing_records,
        on_record=persist,
        max_total_calls=max_total_calls,
        stats=stats,
    )
    save_results(records, saved_path)
    return records, saved_path


def _non_negative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc

    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")

    return number


def _parse_models(value: str) -> list[CandidateModel]:
    providers = [
        provider.strip().lower()
        for provider in value.split(",")
        if provider.strip()
    ]
    if not providers:
        raise ValueError("At least one model must be selected.")

    models = []
    seen = set()
    for provider in providers:
        if provider in seen:
            continue
        models.append(get_candidate_model(provider))
        seen.add(provider)

    return models


def _completed_keys(records: list[dict[str, Any]]) -> set[tuple[Any, Any]]:
    return {
        _record_key(record)
        for record in records
        if record.get("status") == "success"
    }


def _print_plan(
    benchmark_path: Path,
    output_path: Path,
    questions: list[dict[str, Any]],
    models: list[CandidateModel],
    completed: set[tuple[Any, Any]],
) -> tuple[int, dict[str, int]]:
    per_model = {
        model.provider: sum(
            1
            for question in questions
            if (question.get("question_id"), model.provider) not in completed
        )
        for model in models
    }
    pending = sum(per_model.values())
    skipped = len(questions) * len(models) - pending

    print(f"Benchmark: {benchmark_path}")
    print(f"Output: {output_path}")
    print(
        f"Questions: {len(questions)} | Models: "
        f"{', '.join(model.provider for model in models)} | "
        f"Already completed: {skipped}"
    )
    print(f"Planned API calls: {pending}")
    for model in models:
        print(f"  {model.provider}: {per_model[model.provider]}")

    cohere_calls = per_model.get("cohere", 0)
    if cohere_calls:
        print(
            "WARNING: Cohere trial keys allow 20 RPM and 1,000 calls/month; "
            f"planned Cohere calls: {cohere_calls}."
        )
        if cohere_calls > 1000:
            print("WARNING: planned Cohere calls exceed the monthly trial limit.")

    zai_model = next((model for model in models if model.provider == "zai"), None)
    if per_model.get("zai", 0) and zai_model is not None:
        thinking = (
            "disabled via extra_body"
            if zai_model.extra_body is not None
            else "default"
        )
        print(
            f"Z.AI: timeout={zai_model.timeout_s:g}s, "
            f"min_interval={zai_model.min_interval_s:g}s, "
            f"max_tokens={zai_model.max_tokens}, empty-response retries up to "
            f"{zai_model.empty_retry_max_tokens}, thinking={thinking}."
        )

    return pending, per_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the candidate LLM benchmark with resume support."
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK_PATH,
        help="Benchmark JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Results JSON file (default: results/responses/<benchmark>_responses.json).",
    )
    parser.add_argument(
        "--models",
        default=",".join(CANDIDATE_MODELS),
        help="Comma-separated candidate providers.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--limit",
        type=_non_negative_int,
        default=None,
        help="Use the first N questions.",
    )
    selection.add_argument(
        "--sample",
        type=_non_negative_int,
        default=None,
        help="Use a deterministic stratified sample of N questions.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Sampling seed (default: 42).",
    )
    parser.add_argument(
        "--zai-thinking-disabled",
        action="store_true",
        help=(
            "Send Z.AI thinking.type=disabled via extra_body. Off by default; "
            "validate with one real call before relying on it."
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Sampling manifest path (default: <output>.manifest.json).",
    )
    parser.add_argument(
        "--max-calls",
        type=_non_negative_int,
        default=None,
        help=(
            "Global API call budget for this run. Defaults for --real to the "
            "worst-case plan (planned calls plus empty-response and transient "
            "retry allowances)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan without making API calls.",
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="Allow real API calls.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the typed confirmation.",
    )
    args = parser.parse_args(argv)

    benchmark_path = Path(args.benchmark)
    output_path = _resolve_output_path(args.output, benchmark_path)

    try:
        models = _parse_models(args.models)
        benchmark = load_benchmark(benchmark_path)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    if args.zai_thinking_disabled:
        models = [
            replace(
                model,
                extra_body={"thinking": {"type": "disabled"}},
            )
            if model.provider == "zai"
            else model
            for model in models
        ]

    questions = benchmark["questions"]
    manifest = None

    if args.sample is not None:
        questions, manifest = stratified_sample(questions, args.sample, args.seed)
        if args.sample > len(benchmark["questions"]):
            print(
                f"Warning: requested {args.sample} questions but only "
                f"{len(benchmark['questions'])} are available."
            )
    elif args.limit is not None:
        questions = questions[: args.limit]

    if manifest is not None:
        manifest_path = (
            Path(args.manifest)
            if args.manifest is not None
            else output_path.with_name(f"{output_path.stem}.manifest.json")
        )
        _write_json_atomic(manifest_path, manifest)
        print(f"Sample manifest: {manifest_path}")

    completed = _completed_keys(load_results(output_path))
    pending, _ = _print_plan(
        benchmark_path,
        output_path,
        questions,
        models,
        completed,
    )

    default_max_calls = pending * DEFAULT_MAX_ATTEMPTS_PER_PAIR
    max_total_calls = (
        default_max_calls if args.max_calls is None else args.max_calls
    )

    if pending:
        if args.max_calls is None:
            print(
                f"Default --real call budget: {default_max_calls} calls = "
                f"{pending} planned + {pending} empty-response retries + "
                f"{pending * 2} transient retries "
                "(at most one 429/timeout retry per attempt)."
            )
        elif pending > args.max_calls:
            print(
                f"WARNING: {pending} calls are pending but --max-calls is "
                f"{args.max_calls}; the run will stop at the limit."
            )

    if pending == 0:
        print("Nothing to do: all selected records are already successful.")
        print("Calls made / planned: 0 / 0")
        return 0

    if args.dry_run:
        print(f"Dry run: no API calls made. Calls made / planned: 0 / {pending}")
        return 0

    if not args.real:
        print(
            "Refusing to make real API calls without --real. "
            "Use --dry-run to preview.",
            file=sys.stderr,
        )
        return 2

    if not args.yes:
        confirmation = input(
            f"Type 'run' to send {pending} real API calls: "
        ).strip()
        if confirmation != "run":
            print("Aborted: no API calls made.")
            return 1

    stats = RunnerStats(planned_calls=pending)

    try:
        records, saved_path = run_benchmark_file(
            benchmark_path,
            output_path,
            models=models,
            questions=questions,
            max_total_calls=max_total_calls,
            stats=stats,
        )
    except RunnerStopped as exc:
        print(f"Calls made / planned: {stats.calls_made} / {pending}")
        print(f"Run stopped: {exc}", file=sys.stderr)
        return 3

    success = sum(1 for record in records if record.get("status") == "success")
    errors = sum(1 for record in records if record.get("status") == "error")
    print(
        f"Saved {len(records)} records to {saved_path} "
        f"(success={success}, error={errors})."
    )
    print(f"Calls made / planned: {stats.calls_made} / {pending}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

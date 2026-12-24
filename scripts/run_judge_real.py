"""Run the LLM judge on a reproducible subset of real candidate answers."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.judge.client import LiteLLMJudgeClient
from src.judge.evaluator import (
    JudgeClient,
    JudgeConfig,
    _questions_by_id,
    evaluate_file,
)
from src.judge.pairwise import run_pairwise, save_ranking
from src.judge.prompts import build_pairwise_prompt, build_scoring_prompt

DEFAULT_RESPONSES = Path("results/test_run_3q.json")
DEFAULT_QUESTIONS = Path("data/benchmark/benchmark.json")
DEFAULT_OUT_DIR = Path("results/judge_runs/2026-12-15")
DEFAULT_N = 20
DEFAULT_SEED = 42
CHUNK_SIZE = 5
MIN_ELIGIBLE = 12
BACKOFF_SECONDS = (5, 15, 45)
DEFAULT_MIN_INTERVAL_S = 13.0
DEFAULT_MAX_429_WAITS = 20
INCOMPLETE_MARKERS = (
    "budget exhausted",
    "authentication/authorization failed",
    "rate-limit wait cap reached",
    "daily limit reached",
)
VALID_STEPS = ("score", "pairwise", "rank")

_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(?:bearer|authorization)\s+\S+"),
    re.compile(r"(?i)\b(?:api[_-]?key|token|secret|password)\s*[=:]\s*\S+"),
    re.compile(r"\b(?:sk-|gsk_|AIza|xai-)[A-Za-z0-9_-]{8,}\b"),
)


class BudgetExceeded(RuntimeError):
    """Raised when the configured number of judge calls is exhausted."""


class JudgeAuthError(RuntimeError):
    """Raised on a non-retryable authentication or authorization error."""

    def __init__(self, code: int) -> None:
        self.code = code
        super().__init__(f"judge authentication/authorization failed (HTTP {code})")


class RateLimitStopped(RuntimeError):
    """Raised when rate limiting requires stopping the run cleanly."""


def redact(text: object) -> str:
    """Remove common secret patterns from a message before printing it."""
    value = str(text)
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub("***", value)
    return value


def _status_code(exc: BaseException) -> int | None:
    """Best-effort extraction of an HTTP status code from an exception."""
    for attr in ("status_code", "http_status", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    response = getattr(exc, "response", None)
    if response is not None:
        value = getattr(response, "status_code", None)
        if isinstance(value, int):
            return value
    match = re.search(r"\b(401|402|403|429)\b", str(exc))
    return int(match.group(1)) if match else None


_UNIT_SECONDS = {
    "ms": 0.001,
    "millisecond": 0.001,
    "milliseconds": 0.001,
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
}
_DURATION_COMPONENT = re.compile(
    r"(\d+(?:\.\d+)?)\s*"
    r"(ms|milliseconds?|seconds?|secs?|minutes?|mins?|hours?|hrs?|s|m|h)"
    r"(?![a-z])",
    re.IGNORECASE,
)


def _parse_duration(value: object) -> float | None:
    """Parse a duration such as ``12.5s``, ``1m2s`` or a plain number of seconds."""
    text = str(value).strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        seconds = None
    if seconds is not None:
        if seconds > 1_000_000_000_000:
            seconds /= 1000.0
        if seconds > 1_000_000_000:
            return max(0.0, seconds - time.time())
        return seconds if seconds >= 0 else None

    total = 0.0
    found = False
    for number, unit in _DURATION_COMPONENT.findall(text):
        total += float(number) * _UNIT_SECONDS[unit.lower()]
        found = True
    return total if found else None


def _header_values(exc: BaseException, names: Sequence[str]) -> list[object]:
    sources = [getattr(exc, "headers", None)]
    response = getattr(exc, "response", None)
    if response is not None:
        sources.append(getattr(response, "headers", None))

    values: list[object] = []
    for source in sources:
        if source is None or not hasattr(source, "items"):
            continue
        try:
            lowered = {str(key).lower(): value for key, value in source.items()}
        except Exception:  # noqa: BLE001
            lowered = None
        if lowered is None:
            continue
        for name in names:
            if name in lowered:
                values.append(lowered[name])
    return values


def _extract_retry_after(exc: BaseException) -> float | None:
    """Best-effort extraction of a Retry-After/reset delay, in seconds."""
    candidates: list[float] = []
    for value in _header_values(
        exc,
        (
            "retry-after",
            "x-ratelimit-reset-requests",
            "x-ratelimit-reset-tokens",
            "x-ratelimit-reset",
            "x-rate-limit-reset",
        ),
    ):
        parsed = _parse_duration(value)
        if parsed is not None:
            candidates.append(parsed)

    message = str(exc)
    patterns = (
        re.compile(r"retry[- ]after[:\s]+([^\n;]+)", re.IGNORECASE),
        re.compile(
            r"(?:try again|retry|reset|wait)\s+(?:in|after)\s+([^\n;]+)",
            re.IGNORECASE,
        ),
    )
    for pattern in patterns:
        for match in pattern.finditer(message):
            parsed = _parse_duration(match.group(1))
            if parsed is not None:
                candidates.append(parsed)
    return max(candidates) if candidates else None


def _classify_429(exc: BaseException) -> tuple[str, bool]:
    """Return (limit label, is_daily_limit) parsed from a 429 message."""
    text = str(exc).lower()
    if re.search(r"tokens?\s*(?:per|/)\s*day|\btpd\b", text):
        return "tokens per day", True
    if re.search(r"requests?\s*(?:per|/)\s*day|\brpd\b", text):
        return "requests per day", True
    if re.search(r"\b(?:per|a)\s+day\b|\bdaily\b", text):
        return "unknown limit", True
    if re.search(r"tokens?\s*(?:per|/)\s*minute|\btpm\b", text):
        return "tokens per minute", False
    if re.search(r"requests?\s*(?:per|/)\s*minute|\brpm\b", text):
        return "requests per minute", False
    return "unknown limit", False


class BudgetedJudgeClient(JudgeClient):
    """Judge client wrapper that enforces a call budget and a simple throttle."""

    def __init__(
        self,
        inner: JudgeClient,
        *,
        max_calls: int,
        min_interval_s: float = 1.0,
        max_429_waits: int = DEFAULT_MAX_429_WAITS,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.inner = inner
        self.max_calls = max_calls
        self.min_interval_s = min_interval_s
        self.max_429_waits = max_429_waits
        self.sleep = sleep
        self.clock = clock
        self.calls = 0
        self.waits = 0
        self.exceeded = False
        self.fatal_error: BaseException | None = None
        self.rate_limit_stopped = False
        self.daily_limit_hit = False
        self.limit_hit: str | None = None
        self.stop_message: str | None = None
        self._last_call_at: float | None = None

    @property
    def model(self) -> str | None:
        return getattr(self.inner, "model", None)

    @property
    def last_usage(self) -> dict[str, int] | None:
        return getattr(self.inner, "last_usage", None)

    @property
    def stopped(self) -> bool:
        return (
            self.exceeded
            or self.fatal_error is not None
            or self.rate_limit_stopped
        )

    def _throttle(self) -> None:
        if self._last_call_at is None or self.min_interval_s <= 0:
            self._last_call_at = self.clock()
            return
        remaining = self.min_interval_s - (self.clock() - self._last_call_at)
        if remaining > 0:
            self.sleep(remaining)
        self._last_call_at = self.clock()

    def complete(self, prompt: str, **params: Any) -> str:
        if self.fatal_error is not None:
            raise JudgeAuthError(_status_code(self.fatal_error) or 0)
        if self.rate_limit_stopped:
            raise RateLimitStopped(self.stop_message or "rate limit stop")
        self._throttle()
        fallback_index = 0
        while True:
            if self.calls >= self.max_calls:
                self.exceeded = True
                raise BudgetExceeded(
                    f"budget exhausted: {self.calls}/{self.max_calls} calls made"
                )
            try:
                result = self.inner.complete(prompt, **params)
            except Exception as exc:
                code = _status_code(exc)
                if code in (401, 402, 403):
                    self.calls += 1
                    self._last_call_at = self.clock()
                    self.fatal_error = exc
                    raise JudgeAuthError(code) from exc
                if code == 429:
                    limit_label, is_daily = _classify_429(exc)
                    self.limit_hit = limit_label
                    if is_daily:
                        self.daily_limit_hit = True
                        self.rate_limit_stopped = True
                        self.stop_message = (
                            f"daily limit reached ({limit_label}); stopping"
                        )
                        raise RateLimitStopped(self.stop_message) from exc
                    if self.waits >= self.max_429_waits:
                        self.rate_limit_stopped = True
                        self.stop_message = (
                            "rate-limit wait cap reached "
                            f"({self.waits}/{self.max_429_waits} waits); stopping"
                        )
                        raise RateLimitStopped(self.stop_message) from exc
                    self.waits += 1
                    delay = _extract_retry_after(exc)
                    if delay is None:
                        index = min(fallback_index, len(BACKOFF_SECONDS) - 1)
                        delay = BACKOFF_SECONDS[index]
                        fallback_index += 1
                    self.sleep(delay)
                    self._throttle()
                    continue
                self.calls += 1
                self._last_call_at = self.clock()
                raise
            self.calls += 1
            self._last_call_at = self.clock()
            return result


class FakeJudge(JudgeClient):
    """Offline judge used by the dry-run mode."""

    model = "dry-run-fake"
    last_usage: dict[str, int] | None = None

    def complete(self, prompt: str, **params: Any) -> str:
        if "comparer deux réponses" in prompt:
            return json.dumps({"winner": "A", "justification": "dry run"}, ensure_ascii=False)
        return json.dumps(
            {
                "accuracy": 3,
                "relevance": 3,
                "completeness": 3,
                "clarity": 3,
                "instruction_following": 3,
                "justification": "dry run",
            },
            ensure_ascii=False,
        )


def _read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def _question_meta(question: dict[str, Any] | None) -> dict[str, Any]:
    question = question or {}
    return {
        "language": question.get("language"),
        "question_type": question.get("question_type"),
        "category": question.get("category"),
        "difficulty": question.get("difficulty"),
    }


def prepare_subset(
    responses_path: str | Path,
    questions_path: str | Path,
    *,
    n: int,
    seed: int,
    question_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Load candidate answers and select a deterministic eligible subset."""
    responses = _read_json(responses_path)
    if not isinstance(responses, list):
        raise TypeError("responses file must contain a JSON list")

    questions_map = _questions_by_id(questions_path)
    by_question: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in responses:
        if not isinstance(record, dict):
            continue
        by_question[str(record.get("question_id"))][str(record.get("model"))] = record

    models = sorted(
        {str(record.get("model")) for record in responses if isinstance(record, dict)}
    )
    if not models:
        raise ValueError("no candidate models found in responses")

    eligible: list[str] = []
    for question_id in sorted(by_question):
        per_model = by_question[question_id]
        if all(
            per_model.get(model, {}).get("status") == "success"
            and isinstance(per_model[model].get("response"), str)
            and per_model[model]["response"].strip()
            for model in models
        ):
            eligible.append(question_id)

    eligible_set = set(eligible)
    if question_ids is not None:
        ineligible = [qid for qid in question_ids if qid not in eligible_set]
        if ineligible:
            raise ValueError(
                "ineligible question ids (not all models succeeded with "
                f"non-empty answers): {', '.join(ineligible)}"
            )
        selected = list(question_ids)
        selection_rule = "manual"
        effective_n: int | None = len(selected)
        effective_seed: int | None = None
    else:
        selected = _select_questions(eligible, questions_map, n=n, seed=seed)
        selection_rule = "seeded random"
        effective_n = n
        effective_seed = seed

    selected_set = set(selected)
    subset_records = [
        record
        for question_id in selected
        for record in responses
        if isinstance(record, dict)
        and str(record.get("question_id")) == question_id
        and str(record.get("model")) in models
    ]

    return {
        "responses_path": Path(responses_path),
        "questions_path": Path(questions_path),
        "questions_map": questions_map,
        "responses_by_question": by_question,
        "models": models,
        "eligible": eligible,
        "selected": selected,
        "selected_set": selected_set,
        "subset_records": subset_records,
        "seed": effective_seed,
        "n": effective_n,
        "selection_rule": selection_rule,
    }


def _select_questions(
    eligible: Sequence[str],
    questions_map: dict[str, dict[str, Any]],
    *,
    n: int,
    seed: int,
) -> list[str]:
    if n <= 0:
        raise ValueError("n must be positive")
    if len(eligible) <= n:
        return sorted(eligible)

    by_language: dict[str, list[str]] = defaultdict(list)
    for question_id in sorted(eligible):
        language = str(questions_map.get(question_id, {}).get("language") or "unknown")
        by_language[language].append(question_id)

    for language, question_ids in by_language.items():
        random.Random(f"{seed}-{language}").shuffle(question_ids)

    languages = sorted(by_language)
    selected: list[str] = []
    while len(selected) < n:
        progressed = False
        for language in languages:
            if by_language[language] and len(selected) < n:
                selected.append(by_language[language].pop())
                progressed = True
        if not progressed:
            break

    if not any(
        questions_map.get(question_id, {}).get("question_type") == "open_ended"
        for question_id in selected
    ):
        open_ended = sorted(
            question_id
            for question_id in eligible
            if questions_map.get(question_id, {}).get("question_type") == "open_ended"
        )
        replaced = False
        for candidate in open_ended:
            language = questions_map.get(candidate, {}).get("language")
            for index in range(len(selected) - 1, -1, -1):
                current = questions_map.get(selected[index], {})
                if (
                    current.get("question_type") != "open_ended"
                    and current.get("language") == language
                ):
                    selected[index] = candidate
                    replaced = True
                    break
            if replaced:
                break
        if not replaced and open_ended:
            selected[-1] = open_ended[0]

    return sorted(selected)


def _planned_calls(
    selected: Sequence[str], models: Sequence[str], steps: Sequence[str]
) -> tuple[int, int, int]:
    pairs = len(models) * (len(models) - 1) // 2
    score_calls = len(selected) * len(models) if "score" in steps else 0
    pairwise_calls = len(selected) * pairs * 2 if "pairwise" in steps else 0
    return score_calls, pairwise_calls, score_calls + pairwise_calls


def _estimate_tokens(
    subset: dict[str, Any],
    steps: Sequence[str],
    config: JudgeConfig,
    planned_calls: int,
) -> tuple[int, int]:
    selected = subset["selected"]
    questions_map = subset["questions_map"]
    responses_by_question = subset["responses_by_question"]
    models = subset["models"]
    characters = 0

    if "score" in steps:
        for question_id in selected:
            question = questions_map.get(question_id, {})
            for model in models:
                characters += len(
                    build_scoring_prompt(
                        question.get("question", ""),
                        question.get("reference_answer", ""),
                        responses_by_question[question_id][model]["response"],
                        language=question.get("language"),
                        choices=question.get("choices"),
                        correct_choice_index=question.get("correct_choice_index"),
                    )
                )

    if "pairwise" in steps:
        for question_id in selected:
            question = questions_map.get(question_id, {})
            answers = {
                model: responses_by_question[question_id][model]["response"]
                for model in models
            }
            for model_a, model_b in combinations(models, 2):
                for first, second in ((model_a, model_b), (model_b, model_a)):
                    characters += len(
                        build_pairwise_prompt(
                            question.get("question", ""),
                            question.get("reference_answer", ""),
                            answers[first],
                            answers[second],
                            language=question.get("language"),
                            choices=question.get("choices"),
                            correct_choice_index=question.get("correct_choice_index"),
                        )
                    )

    input_tokens = characters // 4
    output_tokens = planned_calls * config.max_tokens
    return input_tokens, output_tokens


def _write_subset(
    subset: dict[str, Any],
    out_dir: Path,
    *,
    steps: Sequence[str],
    planned_calls: int,
    config: JudgeConfig,
) -> None:
    _write_json(out_dir / "responses" / "judge_subset.json", subset["subset_records"])
    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "responses_source": str(subset["responses_path"]),
        "questions_source": str(subset["questions_path"]),
        "seed": subset["seed"],
        "requested_n": subset["n"],
        "selection_rule": subset["selection_rule"],
        "selected_question_ids": list(subset["selected"]),
        "eligible_count": len(subset["eligible"]),
        "selected_count": len(subset["selected"]),
        "models": subset["models"],
        "steps": list(steps),
        "planned_calls": planned_calls,
        "judge_model": config.model,
        "judge_params": config.as_dict(),
        "selected": [
            {
                "question_id": question_id,
                **_question_meta(subset["questions_map"].get(question_id)),
            }
            for question_id in subset["selected"]
        ],
    }
    _write_json(out_dir / "manifest.json", manifest)


def _chunks(selected: Sequence[str], size: int = CHUNK_SIZE) -> list[list[str]]:
    return [list(selected[index : index + size]) for index in range(0, len(selected), size)]


def _chunk_path(out_dir: Path, kind: str, number: int) -> Path:
    return out_dir / "chunks" / kind / f"chunk_{number:03d}.json"


def _chunk_complete(
    path: Path,
    question_ids: Sequence[str],
    *,
    step: str,
    models: Sequence[str],
) -> bool:
    if not path.is_file():
        return False
    try:
        data = _read_json(path)
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, list):
        return False
    if any(
        any(marker in str(record.get("error", "")).lower() for marker in INCOMPLETE_MARKERS)
        for record in data
        if isinstance(record, dict)
    ):
        return False

    expected_question_ids = set(question_ids)
    if step == "score":
        expected = {
            (question_id, model)
            for question_id in question_ids
            for model in models
        }
        seen = {
            (str(record.get("question_id")), str(record.get("model")))
            for record in data
            if isinstance(record, dict)
        }
        return expected <= seen

    if step == "pairwise":
        seen_questions = {
            str(record.get("question_id"))
            for record in data
            if isinstance(record, dict)
        }
        pairs_per_question = len(models) * (len(models) - 1) // 2 * 2
        return (
            expected_question_ids <= seen_questions
            and len(data) >= len(question_ids) * pairs_per_question
        )

    return False


def _merge_chunks(out_dir: Path, kind: str, count: int) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for number in range(1, count + 1):
        path = _chunk_path(out_dir, kind, number)
        data = _read_json(path)
        if not isinstance(data, list):
            raise TypeError(f"{path} must contain a JSON list")
        merged.extend(data)
    return merged


def _is_incomplete_record(record: Any) -> bool:
    return isinstance(record, dict) and any(
        marker in str(record.get("error", "")).lower()
        for marker in INCOMPLETE_MARKERS
    )


def _load_chunk_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        data = _read_json(path)
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    return [record for record in data if isinstance(record, dict)]


def _score_chunk(
    chunk: Sequence[str],
    subset: dict[str, Any],
    client: JudgeClient,
    config: JudgeConfig,
    *,
    out_dir: Path,
    number: int,
    budget: BudgetedJudgeClient,
) -> None:
    """Score a chunk, resuming at the (question_id, model) level."""
    models = subset["models"]
    path = _chunk_path(out_dir, "evaluations", number)
    expected = [(question_id, model) for question_id in chunk for model in models]
    expected_set = set(expected)

    completed: dict[tuple[str, str], dict[str, Any]] = {}
    for record in _load_chunk_records(path):
        key = (str(record.get("question_id")), str(record.get("model")))
        if (
            key in expected_set
            and record.get("status") in ("success", "skipped")
            and not _is_incomplete_record(record)
        ):
            completed[key] = record

    missing = [key for key in expected if key not in completed]
    if missing:
        missing_set = set(missing)
        chunk_set = set(chunk)
        responses = [
            record
            for record in subset["subset_records"]
            if str(record.get("question_id")) in chunk_set
            and (str(record.get("question_id")), str(record.get("model")))
            in missing_set
        ]
        temporary_responses = (
            out_dir / "chunks" / ".tmp" / f"responses_{number:03d}.json"
        )
        temporary_evaluations = (
            out_dir / "chunks" / ".tmp" / f"evaluations_{number:03d}.json"
        )
        _write_json(temporary_responses, responses)
        new_records = evaluate_file(
            temporary_responses,
            subset["questions_map"],
            client,
            config=config,
            output_path=temporary_evaluations,
        )
        temporary_responses.unlink(missing_ok=True)
        temporary_evaluations.unlink(missing_ok=True)
        for record in new_records:
            if not isinstance(record, dict):
                continue
            key = (str(record.get("question_id")), str(record.get("model")))
            if key in missing_set:
                completed[key] = record

    _write_json(path, [completed[key] for key in expected if key in completed])


def _pairwise_chunk(
    chunk: Sequence[str],
    subset: dict[str, Any],
    client: JudgeClient,
    config: JudgeConfig,
    *,
    seed: int,
    out_dir: Path,
    number: int,
    budget: BudgetedJudgeClient,
) -> None:
    """Run pairwise comparisons for a chunk, resuming by question_id."""
    models = subset["models"]
    pairs_per_question = len(models) * (len(models) - 1) // 2 * 2
    path = _chunk_path(out_dir, "pairwise", number)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in _load_chunk_records(path):
        grouped[str(record.get("question_id"))].append(record)

    completed_questions = {
        question_id
        for question_id in chunk
        if len(grouped.get(question_id, [])) >= pairs_per_question
        and all(
            record.get("status") == "success"
            and not _is_incomplete_record(record)
            for record in grouped.get(question_id, [])
        )
    }

    results = [
        record
        for question_id in chunk
        if question_id in completed_questions
        for record in grouped.get(question_id, [])
    ]

    for question_id in chunk:
        if question_id in completed_questions:
            continue
        answers = {
            model: subset["responses_by_question"][question_id][model]["response"]
            for model in models
        }
        temporary = (
            out_dir / "chunks" / ".tmp" / f"pairwise_{number:03d}_{question_id}.json"
        )
        comparisons = run_pairwise(
            answers=answers,
            models=models,
            client=client,
            question_id=question_id,
            config=config,
            seed=seed,
            include_reversed=True,
            questions=subset["questions_map"],
            output_path=temporary,
        )
        temporary.unlink(missing_ok=True)
        results.extend(comparisons)
        _write_json(
            path,
            [
                record
                for current_id in chunk
                for record in results
                if str(record.get("question_id")) == current_id
            ],
        )
        if budget.stopped:
            break


def run_pipeline(
    subset: dict[str, Any],
    out_dir: Path,
    client: JudgeClient,
    budget: BudgetedJudgeClient,
    config: JudgeConfig,
    *,
    steps: Sequence[str],
    planned_calls: int,
) -> None:
    _write_subset(
        subset,
        out_dir,
        steps=steps,
        planned_calls=planned_calls,
        config=config,
    )
    chunks = _chunks(subset["selected"])
    models = subset["models"]

    for number, chunk in enumerate(chunks, start=1):
        chunk_set = set(chunk)
        chunk_responses = [
            record
            for record in subset["subset_records"]
            if str(record.get("question_id")) in chunk_set
        ]
        _write_json(_chunk_path(out_dir, "responses", number), chunk_responses)

        if "score" in steps:
            _score_chunk(
                chunk,
                subset,
                client,
                config,
                out_dir=out_dir,
                number=number,
                budget=budget,
            )
            if budget.stopped:
                return

        if "pairwise" in steps:
            _pairwise_chunk(
                chunk,
                subset,
                client,
                config,
                seed=subset["seed"],
                out_dir=out_dir,
                number=number,
                budget=budget,
            )
            if budget.stopped:
                return

    if budget.stopped:
        return

    if "score" in steps:
        evaluations = _merge_chunks(out_dir, "evaluations", len(chunks))
        _write_json(
            out_dir / "evaluations" / "evaluations_judge_subset.json", evaluations
        )

    if "pairwise" in steps:
        comparisons = _merge_chunks(out_dir, "pairwise", len(chunks))
        _write_json(
            out_dir / "pairwise" / "pairwise_judge_subset.json", comparisons
        )

    if "rank" in steps:
        pairwise_path = out_dir / "pairwise" / "pairwise_judge_subset.json"
        if not pairwise_path.is_file():
            raise FileNotFoundError(
                "ranking requires an existing pairwise result file"
            )
        save_ranking(
            pairwise_path,
            models=models,
            output_path=out_dir / "rankings" / "ranking_judge_subset.json",
        )


def _step_records(
    out_dir: Path, kind: str, merged_name: str
) -> list[dict[str, Any]]:
    merged = out_dir / kind / merged_name
    if merged.is_file():
        data = _read_json(merged)
        return data if isinstance(data, list) else []

    records: list[dict[str, Any]] = []
    directory = out_dir / "chunks" / kind
    if directory.is_dir():
        for path in sorted(directory.glob("chunk_*.json")):
            records.extend(_load_chunk_records(path))
    return records


def _status_counts(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts = {"success": 0, "skipped": 0, "error": 0}
    for record in records:
        status = str(record.get("status"))
        counts[status] = counts.get(status, 0) + 1
    return counts


def _first_error(records: Sequence[dict[str, Any]]) -> str | None:
    for record in records:
        error = record.get("error")
        if not error:
            continue
        label = record.get("model")
        if not label and record.get("pair"):
            label = ",".join(str(item) for item in record["pair"])
        location = f"{record.get('question_id')} {label or ''}".strip()
        return f"{location}: {redact(error)}"
    return None


def _print_step_counts(
    step: str, records: Sequence[dict[str, Any]]
) -> None:
    if not records:
        print(f"{step}: not run (no records)")
        return
    counts = _status_counts(records)
    print(
        f"{step}: success={counts['success']} skipped={counts['skipped']} "
        f"error={counts['error']} (records={len(records)})"
    )
    error = _first_error(records)
    print(f"  first error: {error}" if error else "  first error: none")


def _summary(
    out_dir: Path,
    budget: BudgetedJudgeClient,
    planned_calls: int,
    steps: Sequence[str],
) -> None:
    print("-" * 70)
    print(
        f"Calls made: {budget.calls} / planned {planned_calls} / "
        f"429 waits: {budget.waits}"
    )
    print(
        f"Budget max calls: {budget.max_calls}; "
        f"429 wait cap: {budget.max_429_waits}"
    )
    if budget.limit_hit is not None:
        print(f"Limit hit: {budget.limit_hit}")
    if budget.exceeded:
        print("Budget exhausted; completed chunks were kept. Re-run to resume.")
    if budget.daily_limit_hit:
        print(
            "Stopped: daily limit reached; completed chunks were kept. "
            "Re-run to resume."
        )
    elif budget.rate_limit_stopped:
        print(
            "Stopped: rate-limit wait cap reached; completed chunks were kept. "
            "Re-run to resume."
        )
    if budget.fatal_error is not None:
        print(
            "Stopped on auth error: "
            f"{type(budget.fatal_error).__name__} "
            f"(HTTP {_status_code(budget.fatal_error)}) "
            f"{redact(budget.fatal_error)}"
        )

    if "score" in steps:
        _print_step_counts(
            "Score",
            _step_records(
                out_dir, "evaluations", "evaluations_judge_subset.json"
            ),
        )

    if "pairwise" in steps:
        _print_step_counts(
            "Pairwise",
            _step_records(out_dir, "pairwise", "pairwise_judge_subset.json"),
        )

    if "rank" in steps:
        ranking_path = out_dir / "rankings" / "ranking_judge_subset.json"
        if ranking_path.is_file():
            ranking = _read_json(ranking_path)
            rows = ranking.get("ranking", []) if isinstance(ranking, dict) else []
            print(f"Rank: {ranking_path}")
            for row in rows:
                print(
                    f"  {row.get('rank')}. {row.get('model')} "
                    f"points={row.get('points')} wins={row.get('wins')} "
                    f"losses={row.get('losses')} ties={row.get('ties')}"
                )
        else:
            print("Rank: not available (ranking was not produced)")


def _print_plan(
    subset: dict[str, Any],
    *,
    steps: Sequence[str],
    planned_calls: int,
    score_calls: int,
    pairwise_calls: int,
    max_calls: int,
    min_interval: float,
    estimated_input: int,
    estimated_output: int,
    out_dir: Path,
    judge_model: str,
) -> None:
    selected = subset["selected"]
    languages = Counter(
        subset["questions_map"].get(question_id, {}).get("language")
        for question_id in selected
    )
    question_types = Counter(
        subset["questions_map"].get(question_id, {}).get("question_type")
        for question_id in selected
    )
    print(f"Responses: {subset['responses_path']}")
    print(f"Questions: {subset['questions_path']}")
    print(f"Eligible questions: {len(subset['eligible'])}")
    print(f"Selected questions: {len(selected)} ({', '.join(selected)})")
    print(f"Selection rule: {subset['selection_rule']}")
    if subset["selection_rule"] == "manual":
        print("Seed: overridden by --question-ids")
    print(f"Models: {', '.join(subset['models'])}")
    print(f"Languages: {dict(languages)}")
    print(f"Question types: {dict(question_types)}")
    print(f"Steps: {', '.join(steps)}")
    print(f"Chunks: {len(_chunks(selected))} x {CHUNK_SIZE}")
    print(
        f"Planned calls: {planned_calls} "
        f"(score {score_calls} + pairwise {pairwise_calls})"
    )
    print(f"Budget max calls: {max_calls}")
    print(f"Min interval: {min_interval:g}s")
    duration = planned_calls * min_interval
    print(
        f"Estimated duration: {planned_calls} x {min_interval:g}s = "
        f"{duration:.1f}s ({duration / 60:.1f} min)"
    )
    print(
        f"Estimated input tokens: ~{estimated_input}; "
        f"max output tokens: <= {estimated_output}"
    )
    print(f"Judge model: {judge_model}")
    print(f"Output directory: {out_dir}")


def _parse_steps(value: str) -> list[str]:
    steps = [step.strip() for step in value.split(",") if step.strip()]
    if not steps:
        raise ValueError("steps must not be empty")
    unknown = sorted(set(steps) - set(VALID_STEPS))
    if unknown:
        raise ValueError(f"unknown steps: {', '.join(unknown)}")
    if len(set(steps)) != len(steps):
        raise ValueError("steps must not contain duplicates")
    return steps


def _parse_question_ids(value: str | None) -> list[str] | None:
    if value is None:
        return None
    question_ids = [part.strip() for part in value.split(",")]
    if not question_ids or any(not question_id for question_id in question_ids):
        raise ValueError("question ids must be a non-empty comma-separated list")
    duplicates = sorted(
        {
            question_id
            for question_id in question_ids
            if question_ids.count(question_id) > 1
        }
    )
    if duplicates:
        raise ValueError(f"duplicate question ids: {', '.join(duplicates)}")
    return question_ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the LLM judge on a reproducible subset of real answers."
    )
    parser.add_argument("--responses", type=Path, default=DEFAULT_RESPONSES)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--question-ids",
        default=None,
        help=(
            "Comma-separated question ids to evaluate; overrides --n and --seed. "
            "All ids must be eligible."
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--steps",
        default="score,pairwise,rank",
        help="Comma-separated steps: score,pairwise,rank.",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help="Call budget; defaults to the exact planned number of calls.",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=None,
        help=(
            "Minimum seconds between judge calls. Defaults to "
            f"{DEFAULT_MIN_INTERVAL_S:g}s for --real and 0 otherwise."
        ),
    )
    parser.add_argument(
        "--max-429-waits",
        type=int,
        default=DEFAULT_MAX_429_WAITS,
        help=(
            "Maximum 429 waits before stopping; 429 waits do not consume "
            f"the call budget. Default: {DEFAULT_MAX_429_WAITS}."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--yes", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.dry_run and args.real:
        parser.error("--dry-run and --real are mutually exclusive")

    try:
        question_ids = _parse_question_ids(args.question_ids)
    except ValueError as exc:
        parser.error(str(exc))
    if question_ids is None and args.n <= 0:
        parser.error("--n must be positive")

    try:
        steps = _parse_steps(args.steps)
    except ValueError as exc:
        parser.error(str(exc))

    if "rank" in steps and "pairwise" not in steps:
        pairwise_existing = args.out_dir / "pairwise" / "pairwise_judge_subset.json"
        if not pairwise_existing.is_file():
            parser.error("rank requires pairwise results or an existing pairwise file")

    try:
        subset = prepare_subset(
            args.responses,
            args.questions,
            n=args.n,
            seed=args.seed,
            question_ids=question_ids,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {type(exc).__name__}: {redact(exc)}")
        return 1

    if question_ids is None and len(subset["eligible"]) < MIN_ELIGIBLE:
        print(
            f"Only {len(subset['eligible'])} eligible questions; "
            f"at least {MIN_ELIGIBLE} are required. Propose a smaller run "
            "or fix the candidate responses first."
        )
        return 1

    score_calls, pairwise_calls, planned_calls = _planned_calls(
        subset["selected"], subset["models"], steps
    )
    max_calls = planned_calls if args.max_calls is None else args.max_calls
    if max_calls < 0:
        parser.error("--max-calls must be >= 0")
    if args.max_429_waits < 0:
        parser.error("--max-429-waits must be >= 0")

    if args.min_interval is None:
        min_interval = DEFAULT_MIN_INTERVAL_S if args.real else 0.0
    else:
        min_interval = args.min_interval
    if min_interval < 0:
        parser.error("--min-interval must be >= 0")

    judge_model = os.getenv("JUDGE_MODEL") or "unknown"
    config = JudgeConfig(model=judge_model, temperature=0.0, max_tokens=1024, max_retries=0)
    estimated_input, estimated_output = _estimate_tokens(
        subset, steps, config, planned_calls
    )

    _print_plan(
        subset,
        steps=steps,
        planned_calls=planned_calls,
        score_calls=score_calls,
        pairwise_calls=pairwise_calls,
        max_calls=max_calls,
        min_interval=min_interval,
        estimated_input=estimated_input,
        estimated_output=estimated_output,
        out_dir=args.out_dir,
        judge_model=judge_model,
    )

    if args.dry_run:
        with tempfile.TemporaryDirectory(prefix="judge-dry-run-") as temporary:
            dry_dir = Path(temporary)
            budget = BudgetedJudgeClient(
                FakeJudge(),
                max_calls=max_calls,
                min_interval_s=0,
                max_429_waits=args.max_429_waits,
            )
            run_pipeline(
                subset,
                dry_dir,
                budget,
                budget,
                config,
                steps=steps,
                planned_calls=planned_calls,
            )
            _summary(dry_dir, budget, planned_calls, steps)
        print("Dry run complete; no API call was made.")
        return 0

    if not args.real:
        print("Plan only. Pass --real to execute or --dry-run to test offline.")
        return 2

    if not os.getenv("JUDGE_MODEL"):
        print("JUDGE_MODEL is not set.")
        return 1

    try:
        real_client = LiteLLMJudgeClient(num_retries=0)
    except ValueError as exc:
        print(f"Error: {redact(exc)}")
        return 1

    config = JudgeConfig(
        model=real_client.model,
        temperature=0.0,
        max_tokens=1024,
        max_retries=0,
    )
    budget = BudgetedJudgeClient(
        real_client,
        max_calls=max_calls,
        min_interval_s=min_interval,
        max_429_waits=args.max_429_waits,
    )

    if not args.yes:
        try:
            answer = input("Type 'run' to start the real judge run: ")
        except EOFError:
            print("No confirmation received; aborted.")
            return 1
        if answer.strip().lower() != "run":
            print("Aborted.")
            return 1

    try:
        run_pipeline(
            subset,
            args.out_dir,
            budget,
            budget,
            config,
            steps=steps,
            planned_calls=planned_calls,
        )
    except KeyboardInterrupt:
        print("Interrupted; completed chunks were kept. Re-run to resume.")
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {type(exc).__name__}: {redact(exc)}")
        return 1

    _summary(args.out_dir, budget, planned_calls, steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())

import json
import sys
from collections import Counter
from pathlib import Path

BENCHMARK_PATH = Path("data/benchmark/benchmark.json")
EXPECTED_TOTAL = 220
EXPECTED_LANGUAGES = {"en": 110, "fr": 110}
EXPECTED_SOURCES = {"custom": 20, "eu_mmlu": 200}

REQUIRED_FIELDS = {
    "question_id",
    "source",
    "source_id",
    "language",
    "category",
    "difficulty",
    "question_type",
    "question",
    "choices",
    "reference_answer",
    "correct_choice_index",
    "evaluation_criteria",
    "tags",
}


def validate_benchmark(path=BENCHMARK_PATH):
    """Validate the structure and consistency of a benchmark JSON file."""
    errors = []

    if not path.exists():
        return [f"Benchmark file not found: {path}"]

    try:
        with open(path, encoding="utf-8") as file:
            benchmark = json.load(file)
    except (json.JSONDecodeError, OSError) as error:
        return [f"Unable to read benchmark: {error}"]

    if not isinstance(benchmark, dict):
        return ["The benchmark root must be a JSON object."]

    metadata = benchmark.get("metadata")
    questions = benchmark.get("questions")

    if not isinstance(metadata, dict):
        return ["Missing or invalid metadata object."]

    if not isinstance(questions, list):
        return ["Missing or invalid questions list."]

    if len(questions) != EXPECTED_TOTAL:
        errors.append(
            f"Expected {EXPECTED_TOTAL} questions, got {len(questions)}."
        )

    if metadata.get("total_questions") != len(questions):
        errors.append(
            "Metadata total_questions does not match the actual count."
        )

    question_ids = []
    languages = Counter()
    sources = Counter()

    for index, question in enumerate(questions, start=1):
        prefix = f"Question #{index}"

        if not isinstance(question, dict):
            errors.append(f"{prefix}: must be a JSON object.")
            continue

        missing_fields = REQUIRED_FIELDS - question.keys()

        if missing_fields:
            errors.append(
                f"{prefix}: missing fields {sorted(missing_fields)}."
            )
            continue

        question_id = question["question_id"]
        question_ids.append(question_id)

        if not isinstance(question_id, str) or not question_id:
            errors.append(f"{prefix}: invalid question_id.")

        if question["language"] not in {"en", "fr"}:
            errors.append(f"{prefix}: invalid language.")

        if question["source"] not in {"custom", "eu_mmlu"}:
            errors.append(f"{prefix}: invalid source.")

        languages[question["language"]] += 1
        sources[question["source"]] += 1

        if not isinstance(question["question"], str) or not question["question"].strip():
            errors.append(f"{prefix}: question text is empty.")

        if question["question_type"] == "multiple_choice":
            choices = question["choices"]
            answer_index = question["correct_choice_index"]

            if not isinstance(choices, list) or len(choices) != 4:
                errors.append(f"{prefix}: MCQ must contain exactly 4 choices.")
                continue

            if not all(isinstance(choice, str) and choice.strip() for choice in choices):
                errors.append(f"{prefix}: choices must be non-empty strings.")

            if not isinstance(answer_index, int) or isinstance(answer_index, bool) or answer_index not in range(4):
                errors.append(f"{prefix}: invalid correct_choice_index.")
            elif question["reference_answer"] != choices[answer_index]:
                errors.append(
                    f"{prefix}: reference_answer does not match the correct choice."
                )

        elif question["question_type"] == "open_ended":
            if question["choices"] is not None:
                errors.append(f"{prefix}: open-ended choices must be null.")

            if question["correct_choice_index"] is not None:
                errors.append(
                    f"{prefix}: open-ended correct_choice_index must be null."
                )

            if not isinstance(question["reference_answer"], str) or not question["reference_answer"].strip():
                errors.append(f"{prefix}: missing reference answer.")

        else:
            errors.append(f"{prefix}: invalid question_type.")

        if not isinstance(question["evaluation_criteria"], list) or not question["evaluation_criteria"]:
            errors.append(f"{prefix}: evaluation_criteria must be a non-empty list.")

        if not isinstance(question["tags"], list):
            errors.append(f"{prefix}: tags must be a list.")

    if len(question_ids) != len(set(question_ids)):
        errors.append("Duplicate question_id values found.")

    if dict(languages) != EXPECTED_LANGUAGES:
        errors.append(
            f"Unexpected language distribution: {dict(languages)}."
        )

    if dict(sources) != EXPECTED_SOURCES:
        errors.append(
            f"Unexpected source distribution: {dict(sources)}."
        )

    return errors


def main():
    errors = validate_benchmark()

    if errors:
        print("BENCHMARK VALIDATION FAILED")
        for error in errors:
            print(f"- {error}")
        sys.exit(1)

    print("BENCHMARK VALIDATION SUCCESSFUL")
    print(f"Total questions: {EXPECTED_TOTAL}")
    print(f"Languages: {EXPECTED_LANGUAGES}")
    print(f"Sources: {EXPECTED_SOURCES}")
    print(f"Validated file: {BENCHMARK_PATH}")


if __name__ == "__main__":
    main()

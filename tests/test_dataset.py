import sys
from collections import Counter
from pathlib import Path

import pytest

# Allow tests to import the project from the src directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from benchmark.dataset import (
    build_benchmark,
    load_custom_questions,
    load_eu_mmlu_questions,
    normalize_custom_questions,
)


def test_load_custom_questions():
    questions = load_custom_questions()

    assert len(questions) == 20

    languages = Counter(q["language"] for q in questions)

    assert languages == {"en": 10, "fr": 10}


def test_normalize_custom_questions():
    questions = normalize_custom_questions(
        load_custom_questions()
    )

    assert len(questions) == 20

    for question in questions:
        assert question["source"] == "custom"
        assert question["question_type"] == "open_ended"
        assert question["question"]
        assert question["reference_answer"]
        assert question["evaluation_criteria"]


RAW_DATA_AVAILABLE = all(
    (PROJECT_ROOT / "data" / "raw" / "eu_mmlu" / config).exists()
    for config in ("EN_GB", "FR_FR")
)
requires_raw_data = pytest.mark.skipif(
    not RAW_DATA_AVAILABLE,
    reason="EU-MMLU raw data is not available locally.",
)


@requires_raw_data
def test_load_eu_mmlu_english():
    questions = load_eu_mmlu_questions("EN_GB")

    assert len(questions) == 100

    for question in questions:
        assert question["language"] == "en"
        assert question["source"] == "eu_mmlu"
        assert question["question_type"] == "multiple_choice"
        assert len(question["choices"]) == 4
        assert question["correct_choice_index"] in range(4)
        assert (
            question["reference_answer"]
            == question["choices"][question["correct_choice_index"]]
        )


@requires_raw_data
def test_load_eu_mmlu_french():
    questions = load_eu_mmlu_questions("FR_FR")

    assert len(questions) == 100

    for question in questions:
        assert question["language"] == "fr"
        assert question["source"] == "eu_mmlu"
        assert len(question["choices"]) == 4
        assert question["correct_choice_index"] in range(4)


@requires_raw_data
def test_eu_mmlu_sampling_is_reproducible():
    first = load_eu_mmlu_questions("EN_GB")
    second = load_eu_mmlu_questions("EN_GB")

    first_ids = [q["source_id"] for q in first]
    second_ids = [q["source_id"] for q in second]

    assert first_ids == second_ids


@requires_raw_data
def test_build_benchmark():
    benchmark = build_benchmark()

    questions = benchmark["questions"]

    assert len(questions) == 220

    # All question IDs must be unique.
    question_ids = [q["question_id"] for q in questions]

    assert len(question_ids) == len(set(question_ids))

    # The benchmark must contain 110 questions per language.
    languages = Counter(q["language"] for q in questions)

    assert languages == {"en": 110, "fr": 110}

    # Check the distribution of data sources.
    sources = Counter(q["source"] for q in questions)

    assert sources == {"custom": 20, "eu_mmlu": 200}

    assert benchmark["metadata"]["total_questions"] == 220

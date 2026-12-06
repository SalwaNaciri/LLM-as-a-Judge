import json
from pathlib import Path

from datasets import load_from_disk


CUSTOM_PATH = Path("data/sample/benchmark_dataset.jsonl")
RAW_PATH = Path("data/raw/eu_mmlu")
OUTPUT_PATH = Path("data/benchmark/benchmark.json")

SAMPLE_SIZE = 100
RANDOM_SEED = 42


def load_custom_questions(path=CUSTOM_PATH):
    """Load the 20 manually prepared questions."""
    questions = []

    with open(path, encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                questions.append(json.loads(line))

    return questions


def normalize_custom_questions(rows):
    """Convert custom questions to the common benchmark schema."""
    normalized = []

    for row in rows:
        normalized.append({
            "source": "custom",
            "source_id": row["id"],
            "language": row["language"],
            "category": row["category"],
            "difficulty": row["difficulty"],
            "question_type": "open_ended",
            "question": row["prompt"],
            "choices": None,
            "reference_answer": row["reference_answer"],
            "correct_choice_index": None,
            "evaluation_criteria": row["evaluation_criteria"],
            "tags": row["tags"],
        })

    return normalized


def load_eu_mmlu_questions(config, sample_size=SAMPLE_SIZE,
                           seed=RANDOM_SEED):
    """Load a reproducible sample of EU-MMLU test questions."""
    dataset_path = RAW_PATH / config

    dataset = load_from_disk(str(dataset_path))["test"]

    if len(dataset) < sample_size:
        raise ValueError(
            f"{config} contains only {len(dataset)} questions."
        )

    selected = dataset.shuffle(seed=seed).select(range(sample_size))

    normalized = []

    for row in selected:
        choices = [
            row["Choice_0"],
            row["Choice_1"],
            row["Choice_2"],
            row["Choice_3"],
        ]

        answer_index = int(row["Answer"])

        if answer_index not in range(4):
            raise ValueError(
                f"Invalid answer index: {answer_index}"
            )

        normalized.append({
            "source": "eu_mmlu",
            "source_id": (
                f"{config}:{row['Split']}:{row['Index']}"
            ),
            "language": row["Language"].lower(),
            "category": row["Subject"],
            "difficulty": None,
            "question_type": "multiple_choice",
            "question": row["Question"],
            "choices": choices,
            "reference_answer": choices[answer_index],
            "correct_choice_index": answer_index,
            "evaluation_criteria": [
                "The selected option must match the correct answer."
            ],
            "tags": [row["Subject"]],
        })

    return normalized


def build_benchmark():
    """Build the complete bilingual benchmark."""
    custom = normalize_custom_questions(
        load_custom_questions()
    )

    english = load_eu_mmlu_questions("EN_GB")
    french = load_eu_mmlu_questions("FR_FR")

    questions = custom + english + french

    for index, question in enumerate(questions, start=1):
        question["question_id"] = f"q{index:03d}"

    if len(questions) != 220:
        raise ValueError(
            f"Expected 220 questions, got {len(questions)}."
        )

    return {
        "metadata": {
            "name": "Bilingual LLM-as-a-Judge Benchmark",
            "version": "1.0",
            "total_questions": len(questions),
            "languages": ["en", "fr"],
            "eu_mmlu_sample_size_per_language": SAMPLE_SIZE,
            "random_seed": RANDOM_SEED,
        },
        "questions": questions,
    }


def save_benchmark(benchmark, path=OUTPUT_PATH):
    """Save the benchmark as a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            benchmark,
            file,
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    benchmark = build_benchmark()
    save_benchmark(benchmark)

    print("Benchmark generated successfully!")
    print("Total questions:", len(benchmark["questions"]))
    print("Output:", OUTPUT_PATH)

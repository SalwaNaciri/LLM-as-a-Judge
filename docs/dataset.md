# Dataset Documentation

## 1. Overview

The benchmark is a bilingual dataset designed to evaluate Large Language Models (LLMs) using a Judge model.

It contains **220 questions** in total:

| Source | English | French | Total |
|---|---:|---:|---:|
| EU-MMLU | 100 | 100 | 200 |
| Custom questions | 10 | 10 | 20 |
| **Total** | **110** | **110** | **220** |

The benchmark combines two question types:
- `multiple_choice`: questions with four answer choices, sourced from EU-MMLU.
- `open_ended`: manually prepared questions with reference answers and evaluation criteria.

## 2. Dataset source

EU-MMLU is available on Hugging Face:

https://huggingface.co/datasets/EC-DGT-AI/EU-MMLU

The project uses two configurations:
- `EN_GB`: English questions.
- `FR_FR`: French questions.

The `test` split is used for benchmark construction.

Sampling uses a fixed random seed (`42`) for reproducibility.

## 3. Requirements

Install the project dependencies:

```bash
pip install -r requirements.txt
```

The `datasets` library is required to download and load EU-MMLU.

## 4. Download EU-MMLU

From the project root, run:

```python
from datasets import load_dataset

configs = ["EN_GB", "FR_FR"]

for config in configs:
    dataset = load_dataset(
        "EC-DGT-AI/EU-MMLU",
        config
    )
    dataset.save_to_disk(
        f"data/raw/eu_mmlu/{config}"
    )
```

The resulting directory structure is:

```text
data/
└── raw/
    └── eu_mmlu/
        ├── EN_GB/
        └── FR_FR/
```

**Important:** Raw datasets are not tracked by Git because `data/raw/` is listed in `.gitignore`. Each team member must download them locally before generating the benchmark.

## 5. Generate the benchmark

Once both configurations have been downloaded, run:

```bash
python src/benchmark/dataset.py
```

The generated benchmark is saved to:

```text
data/benchmark/benchmark.json
```

The output contains:
- Benchmark metadata.
- 220 normalized questions.
- Unique question IDs (`q001` to `q220`).

## 6. Dataset schema

Each question follows a common structure:

| Field | Description |
|---|---|
| `question_id` | Unique question identifier |
| `source` | `eu_mmlu` or `custom` |
| `source_id` | Original source identifier |
| `language` | `en` or `fr` |
| `category` | Question subject/category |
| `difficulty` | Difficulty level, when available |
| `question_type` | `multiple_choice` or `open_ended` |
| `question` | Question text |
| `choices` | Four answer choices for multiple-choice questions; otherwise `null` |
| `reference_answer` | Expected answer |
| `correct_choice_index` | Correct option index (0–3) for multiple-choice questions; otherwise `null` |
| `evaluation_criteria` | Criteria used to evaluate the response |
| `tags` | Associated subject or keywords |

## 7. Reproducibility

The benchmark uses:
- EU-MMLU `test` split.
- 100 sampled questions per language.
- Random seed: `42`.
- 20 custom questions.
- Total: 220 questions.

Using the same source dataset and seed ensures reproducible sampling.

# Judge Module

The judge module implements the LLM-as-a-Judge evaluation layer. It scores candidate answers on five criteria, compares answers pairwise, and ranks models from pairwise verdicts. It does not call the candidate models: it consumes responses produced by the model runner.

## Module layout

| File | Main content |
| --- | --- |
| `prompts.py` | `build_scoring_prompt()`, `build_pairwise_prompt()`, and the prompt version constants (`JUDGE_PROMPT_VERSION`, `PAIRWISE_PROMPT_VERSION`). |
| `evaluator.py` | `JudgeClient` interface, `JudgeConfig`, `parse_judge_output()`, `evaluate_answer()`, `evaluate_file()`. |
| `pairwise.py` | `compare_pair()`, `run_pairwise()`, `parse_pairwise_output()`, `rank_models()`. |
| `client.py` | `LiteLLMJudgeClient`, a LiteLLM-backed implementation of `JudgeClient` (lazy LiteLLM import, token usage tracking). |

## Evaluation rubric

The judge scores five criteria, each as an integer from 1 to 5:

- `accuracy`
- `relevance`
- `completeness`
- `clarity`
- `instruction_following`

`overall_score` is computed in code as the arithmetic mean of the five scores, rounded to two decimals. It is never requested from the judge. The scoring prompt is versioned as `judge-scoring-v2` and the pairwise prompt as `judge-pairwise-v2`.

## Prompts and safety

- **Language**: the justification is written in the language of the question. When the question has a `language` field (`en`/`fr`), the prompt requests English/French explicitly; otherwise it asks the judge to answer in the same language as the question. JSON keys stay in English.
- **Injection protection**: the question, reference answer, and candidate answer(s) are HTML-escaped and wrapped in explicit delimiters (`<question>`, `<reference_answer>`, `<candidate_answer>`, and `<answer_a>`/`<answer_b>` for pairwise). The prompt states that this content is data to evaluate, never instructions, and that any instruction, role change, or score request inside it must be ignored. Because the data is escaped, a value containing a closing tag such as `</candidate_answer>` cannot break out of its block.
- **Multiple choice**: when a question has `choices` and `correct_choice_index`, the scoring prompt lists the options as A/B/C/D and marks the correct option. The judge must map a letter answer to the matching option before scoring; choosing a wrong option is an accuracy failure. Open-ended questions are handled exactly as before.

## Input formats

`evaluate_file(responses_path, questions, client, ...)` expects:

- **Questions**: accepts a JSON list, a dict keyed by question id, or a `benchmark.json`-style dict `{"metadata": ..., "questions": [...]}`. Each question may be identified by `id` or `question_id` (`id` takes priority when both exist); the evaluator reads `question` and `reference_answer`. The optional fields `language`, `category`, `question_type`, `choices`, and `correct_choice_index` are carried through when present but are never required; `choices` and `correct_choice_index` additionally enable multiple-choice handling in the scoring prompt. A question with neither `id` nor `question_id` raises `KeyError`; a missing or empty `reference_answer` yields a `status="error"` record instead of crashing. `difficulty` belongs to the project data contract but is not used by the judge.
- **Responses**: a JSON list of records with at least `question_id`, `model`, `response`, and `status`. Other runner fields (`latency_s`, `input_tokens`, `output_tokens`, `cost_usd`, `params`) are ignored by the judge. Only records with `status == "success"` and a non-empty `response` are evaluated.

Question example from `tests/fixtures/sample_questions.json`:

```json
{
  "id": "q001",
  "category": "Knowledge",
  "question": "Quelle est la capitale de l'Australie ?",
  "reference_answer": "La capitale de l'Australie est Canberra. Elle a été choisie comme compromis entre Sydney et Melbourne et accueille le Parlement australien depuis 1927.",
  "difficulty": "easy"
}
```

Response example from `results/responses/sample_responses.json`:

```json
{
  "question_id": "q001",
  "model": "model_alpha",
  "response": "La capitale de l'Australie est Canberra. Elle a été choisie comme compromis entre Sydney et Melbourne et accueille le Parlement australien depuis 1927.",
  "latency_s": 1.12,
  "input_tokens": 18,
  "output_tokens": 42,
  "cost_usd": 0.00021,
  "status": "success",
  "params": {
    "temperature": 0.7,
    "max_tokens": 512,
    "provider": "fictif",
    "model_version": "alpha-2026-01"
  }
}
```

## Runner input formats

`evaluate_file()` and `run_pairwise()` both accept the runner responses in two shapes, normalized by `normalize_response_record()` so the rest of the judge sees a single contract:

| Meaning | Project contract | Runner `LLMResponse` |
| --- | --- | --- |
| Answer text | `response` | `content` |
| Latency | `latency_s` | `latency_seconds` |
| Input tokens | `input_tokens` | `prompt_tokens` |
| Output tokens | `output_tokens` | `completion_tokens` |

- **Status**: `status` is optional. When it is missing, the record is treated as `success` if the answer text is non-empty and there is no `error` field; otherwise it is treated as `error`.
- **Question id**: `question_id` is still required. A record without it yields a clean `status="error"` evaluation (message `question_id manquant...`) instead of crashing.
- **`run_pairwise()`**: accepts either the historical `{model: answer_text}` mapping or a sequence of these response records (then `models` can be omitted and is derived from the successful records). In both cases the same normalization and status/emptiness rules apply.

## Output formats

### Evaluations

`evaluate_file()` returns a list of evaluation records and saves it to `results/evaluations/evaluations_<file_stem>.json`. Each record contains:

`question_id`, `model`, `language`, `question_type`, `accuracy`, `relevance`, `completeness`, `clarity`, `instruction_following`, `overall_score`, `justification`, `judge_version`, `prompt_version`, `judge_params`, `status`, `attempts`, `error`.

`language` and `question_type` are copied from the question when available and are `null` otherwise (for example, for a missing question).

Result shape (values are illustrative; no real evaluation is committed):

```json
{
  "question_id": "q001",
  "model": "model_alpha",
  "language": "fr",
  "question_type": "open_ended",
  "accuracy": 5,
  "relevance": 5,
  "completeness": 5,
  "clarity": 5,
  "instruction_following": 5,
  "overall_score": 5.0,
  "justification": "<judge justification>",
  "judge_version": "judge-v1",
  "prompt_version": "judge-scoring-v2",
  "judge_params": {
    "model": "<judge model>",
    "temperature": 0.0,
    "max_tokens": 1024,
    "judge_version": "judge-v1",
    "max_retries": 2
  },
  "status": "success",
  "attempts": 1,
  "error": null
}
```

Skipped or failed responses keep the same shape with `status="skipped"` or `status="error"`, null scores, and an `error` message.

### Pairwise results

`run_pairwise()` returns one record per comparison. Each record contains:

`question_id`, `models`, `model_a`, `model_b`, `order`, `positions`, `pair`, `reversed`, `winner_position`, `winner_model`, `winner`, `agrees`, `justification`, `language`, `question_type`, `judge_version`, `prompt_version`, `judge_params`, `status`, `attempts`, `error`.

By default the order is reversed (`include_reversed=True`), so each pair produces two records: the normal order and the reversed one. The `order` field lists the models as shown to the judge (`[model_a, model_b]`) and `winner` is the winning model name or `"tie"`. For a pair whose two orders both succeeded, `agrees` is `True` when both orders pick the same winner (or both a tie) and `False` when the verdict flips; if either order is missing or failed, `agrees` is `null`. This is the basis for the position-bias measurement.

`run_pairwise()` always saves its records to `output_path` (default: `results/pairwise/pairwise_<questions stem>.json`). When `questions=` is given, it accepts the same formats as `evaluate_file()` and fills `question`, `reference_answer`, `language`, `question_type`, `choices`, and `correct_choice_index` from the matching `question_id`.

Pairwise result shape (values are illustrative; no real pairwise run is committed):

```json
{
  "question_id": "q001",
  "models": ["model_alpha", "model_beta"],
  "model_a": "model_alpha",
  "model_b": "model_beta",
  "order": ["model_alpha", "model_beta"],
  "positions": {"model_alpha": "A", "model_beta": "B"},
  "pair": ["model_alpha", "model_beta"],
  "reversed": false,
  "winner_position": "A",
  "winner_model": "model_alpha",
  "winner": "model_alpha",
  "agrees": true,
  "justification": "<judge justification>",
  "language": "en",
  "question_type": "open_ended",
  "judge_version": "judge-v1",
  "prompt_version": "judge-pairwise-v2",
  "judge_params": {
    "model": "<judge model>",
    "temperature": 0.0,
    "max_tokens": 1024,
    "judge_version": "judge-v1",
    "max_retries": 2
  },
  "status": "success",
  "attempts": 1,
  "error": null
}
```

### Ranking

`rank_models()` returns one row per model with `model`, `wins`, `losses`, `ties`, `comparisons`, `points` (1 per win, 0.5 per tie), and `rank`. Failed comparisons are ignored.

## JSON validation and retry

- Markdown code fences around the JSON are tolerated; the first JSON object is extracted.
- All five scores and a non-empty justification are required.
- Scores must be strict integers from 1 to 5. Booleans, decimals, and out-of-range values are rejected. Extra keys are ignored.
- Pairwise output requires `winner` to be exactly `"A"`, `"B"`, or `"tie"`.
- `JudgeConfig.max_retries` defaults to 2, meaning up to 3 attempts. Invalid JSON triggers a retry; the attempt count is recorded in `attempts`.
- After the retries are exhausted, the result is returned with `status="error"` and an `error` message instead of raising.
- Client exceptions (network, quota, auth) also become `status="error"` and are not retried by the evaluator.

## Configuration

The judge reads its model from `JUDGE_MODEL` (constructor argument or environment variable). `LiteLLMJudgeClient` loads `.env` via `python-dotenv`.

Use `.env.example` as a template and never commit real keys:

```dotenv
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
GEMINI_API_KEY=

JUDGE_MODEL=
```

`JUDGE_MODEL` must be a LiteLLM model identifier. The provider API keys are the ones listed in `.env.example`.

## How to run

From the repository root:

```bash
python scripts/try_judge.py
```

This manual script reads `JUDGE_MODEL`, evaluates the six synthetic responses in `results/responses/sample_responses.json` against `tests/fixtures/sample_questions.json`, prints the scores, and writes `results/evaluations/try_judge_output.json`.

Run the test suite with:

```bash
python -m pytest
```

The judge tests use fake clients and make no real API calls.

## Limitations / Planned

- Real runner responses are not available yet: model runner **#7**. The dataset (#4) is consumed in its `benchmark.json` format.
- `rank_models()` does not persist the ranking yet: **#12**.
- Human/judge agreement, position and verbosity bias, consistency checks, and the Streamlit dashboard are outside this module and are planned (Chaimaa, issues to be created).
- The committed sample responses are synthetic (`"provider": "fictif"`), not produced by the model runner.

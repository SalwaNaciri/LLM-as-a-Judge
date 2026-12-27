# LLM-as-a-Judge: Automated Benchmark of Candidate LLMs by Model Judgment

**Report date:** 2026-12-27  
**Project:** Machine Learning & Deep Learning module, Master Big Data & Cloud Computing (BD2C), FSAC, Université Hassan II Casablanca  
**Team:** Hiba (dataset and model runner), Salwa (LLM judge), Chaimaa (reliability and dashboard)  
**Status:** pilot evaluation and final deliverables (issue #27)

## 1. Executive summary

This project builds an automated benchmark in which the same questions are sent to three candidate LLMs, their answers are recorded with latency and token usage, and a separate LLM judge scores each answer on five criteria and compares answers pairwise. A final layer studies the reliability of the judge through human agreement, position bias, verbosity bias, and consistency analysis, and presents the results in a Streamlit dashboard.

The complete pipeline is implemented and tested: 220 bilingual benchmark questions, a unified LiteLLM client, three candidate models, a resumable judge pipeline, blind human rating tools, reliability analyses, and a dashboard. The saved end-to-end experiment is a **pilot**: 8 questions x 3 models = 24 answers, one human rater, 24 successful evaluations, and 48 pairwise comparisons (run `results/judge_runs/2026-12-17/`).

Key pilot findings:

- **Human/judge agreement:** accuracy agreement is strong (Spearman ρ = 0.72, quadratic weighted κ = 0.92, MAE = 0.21); overall-score agreement is moderate (Spearman ρ = 0.55, quadratic weighted κ = 0.23, MAE = 0.45). Both figures use the same 24 answers, 8 questions, and 1 rater.
- **Judge leniency and ceiling:** the judge's mean overall score is 4.875 versus 4.425 for the human rater (+0.45), and the judge gives 5/5 to every answer on relevance and instruction following.
- **Position bias:** no clear position bias in the pilot (flip rate 8.3%, position-A win rate 48.4%, p = 1.0), with wide confidence intervals.
- **Verbosity bias:** individual scoring shows no positive correlation with length, but in pairwise comparisons the longer answer wins 71.0% of non-tie verdicts (p = 0.029).
- **Consistency:** not measured in the pilot because repeated judge evaluations were not run.
- **LoRA experiment:** a separate pairwise-judge fine-tuning experiment improved agreement with human preference on 448 held-out HelpSteer2 validation examples from 43.1% to 53.8% (+10.7 points), versus 42.4% for an always-"B" baseline; details and limitations are in Section 10.

All results are pilot results; they validate the methodology and pipeline but are not a full-scale reliability estimate.

## 2. Context and objective

Comparing several LLMs on the same questions by hand is slow and subjective. The project automates this comparison with an **LLM-as-a-Judge** design:

1. send the same questions to several candidate LLMs through provider APIs;
2. measure latency, token usage, and cost;
3. evaluate each answer with a judge model that is distinct from the candidates;
4. study whether the judge is reliable and where it is biased;
5. present the results in a Streamlit dashboard.

The research questions are:

- **RQ1:** which LLM provides the best answer quality?
- **RQ2:** which LLM offers the best trade-off between quality, latency, and cost?
- **RQ3:** how reliable is the LLM judge compared with human ratings?
- **RQ4:** which biases affect the automatic evaluation?

The project scope is three candidate LLMs plus one separate judge, 100–200 questions across five broad categories, 30 questions rated blindly by humans as a reference, 5-criteria scoring, pairwise comparison with randomized order, and reliability experiments (human agreement, position bias, verbosity bias, consistency; self-preference and robustness only if time allows).

## 3. Architecture

```
data/benchmark/benchmark.json (220 bilingual questions, reference answers)
        |
        v
Model Runner (src/models/, src/benchmark/)
  - unified LiteLLM client: LLMClient
  - three candidate model configs: groq, zai, cohere
  - records response, latency_s, input_tokens, output_tokens, cost_usd, status, params
        |
        v
LLM Judge (src/judge/)
  - 5-criteria scoring prompt -> JSON validation -> evaluate_answer / evaluate_file
  - pairwise prompt (A/B/tie) -> reversed order -> ranking with anti-double-counting
  - runnable end-to-end pipeline: scripts/run_judge_real.py (budget, throttling, resume, chunks)
        |
        v
Reliability (src/reliability/)
  - blind human rating tool -> human_ratings_*.json
  - human/judge agreement (Spearman, quadratic weighted kappa, MAE)
  - position bias (pairwise flips, position-A win rate)
  - verbosity bias (length vs score, pairwise longer-answer wins)
  - consistency (repeated evaluations, ICC, exact match)
        |
        v
Dashboard (dashboard/)
  - reads one judge run directory; overview, model comparison, details, reliability, ranking
```

### Main modules

| Area | Files | Responsibility |
| --- | --- | --- |
| Dataset | `data/benchmark/benchmark.json`, `src/benchmark/dataset.py`, `scripts/validate_benchmark.py` | Build and validate the 220-question benchmark from EU-MMLU and custom questions. |
| Candidate models | `src/models/candidate_models.py`, `src/models/llm_client.py`, `src/benchmark/runner.py` | Unified LiteLLM client and multi-model benchmark runner. |
| Judge | `src/judge/prompts.py`, `src/judge/evaluator.py`, `src/judge/pairwise.py`, `src/judge/client.py`, `scripts/run_judge_real.py` | Scoring prompt, JSON validation, automatic evaluation, pairwise comparison, ranking, resumable real-run pipeline. |
| Reliability | `src/reliability/human_rating.py`, `human_agreement.py`, `position_bias.py`, `verbosity_bias.py`, `consistency.py`, `run_dir.py` | Blind human reference and judge reliability analyses. |
| Dashboard | `dashboard/app.py`, `data.py`, `views.py` | Local-only Streamlit dashboard reading one judge run. |
| Tests | `tests/` | Unit and integration tests with fake clients; no network calls in the test suite. |

### Data contracts

- **Question:** `{id/question_id, category, question, reference_answer, difficulty}` plus optional `language`, `question_type`, `choices`, `correct_choice_index`, `source`, `source_id`, `evaluation_criteria`, `tags`.
- **Candidate response:** `{question_id, model, response, latency_s, input_tokens, output_tokens, cost_usd, status, params}`.
- **Judge evaluation:** `{question_id, model, accuracy, relevance, completeness, clarity, instruction_following, overall_score, justification, judge_version, ...}` with `prompt_version`, `judge_params`, `status`, `attempts`, and `error` for traceability.
- **Judge run directory:** `results/judge_runs/<run-id>/` containing `manifest.json`, `responses/`, `evaluations/`, optional `pairwise/`, `rankings/`, `reports/`, and optional `consistency/` repeats.

The pipeline stores intermediate and final results as JSON/CSV files. No database is used by the current scripts.

## 4. Models and selection rationale

### 4.1 Selected models and recorded configuration

The final candidate configuration is in `src/models/candidate_models.py`; the judge configuration is recorded in every evaluation and in `results/judge_runs/2026-12-17/manifest.json`.

| Role | Provider key | Model identifier | Generation parameters | Credential variable |
| --- | --- | --- | --- | --- |
| Candidate | `groq` | `groq/openai/gpt-oss-120b` | temperature 0.0, max_tokens 1024 | `GROQ_API_KEY` |
| Candidate | `zai` | `zai/glm-4.5-flash` | temperature 0.0, max_tokens 1024 | `ZAI_API_KEY` |
| Candidate | `cohere` | `cohere/command-r7b-12-2024` | temperature 0.0, max_tokens 1024 | `COHERE_API_KEY` |
| Judge | `groq` | `groq/qwen/qwen3.8-27b` | temperature 0.0, max_tokens 1024, max_retries 0 (pilot run), judge_version `judge-v1` | `GROQ_API_KEY` |

Prompt versions recorded for the pilot run are `judge-scoring-v2` and `judge-pairwise-v2`. The judge model is distinct from all three candidate models, as required by the project scope.

### 4.2 Selection rationale

The selection criteria specified for the final deliverables are **quality, cost, latency, availability, and licensing**. The repository records the final model identifiers, LiteLLM provider mappings, and generation parameters, but it does **not** contain a written pre-selection justification or provider pricing/licensing notes. Earlier configuration entries for SambaNova and Gemini were replaced by Z.AI and Cohere in PR #37 (`b5e2ba7`), without a rationale in the commit message. To avoid inventing facts, the missing evidence is recorded here as `TODO`:

| Criterion | Evidence in the repository | Status |
| --- | --- | --- |
| Quality | No pre-selection benchmark comparison is recorded; the pilot results below are post-selection and cover only 8 questions. | `TODO` (document why these three models were chosen) |
| Cost | No provider pricing table with date is recorded. The pilot `cost_usd` field is populated for cohere, `null` for groq, and `0.0` for zai. | `TODO` (record pricing and date; complete cost measurement) |
| Latency | No pre-selection latency comparison is recorded. Pilot observed mean latencies (n = 8 per model): cohere 4.23 s, groq 1.37 s, zai 65.90 s. | `TODO` (record pre-selection latency rationale; pilot timing is not repeated) |
| Availability | Three distinct providers are configured; all 24 answers in the judged pilot are successful. Broader availability/rate-limit comparison is not documented. | `TODO` (record availability assessment) |
| Licensing | No license or usage-terms notes are recorded in the repository. | `TODO` (record model licenses/terms) |
| Identifiers and versions | Exact LiteLLM identifiers are pinned in `src/models/candidate_models.py`; judge identifier, parameters, and prompt versions are in the run manifest/evaluations. | Recorded |
| Separation of judge | Judge identifier differs from all candidate identifiers and uses its own prompt versions. | Recorded |

This report therefore separates what is **verified from repository files** from what remains a documentation `TODO`. No prices or license claims are inferred from model names.

## 5. Dataset

The benchmark (`data/benchmark/benchmark.json`) contains **220 questions** in English and French.

### 5.1 Composition

| Source | English | French | Total |
| --- | ---: | ---: | ---: |
| EU-MMLU | 100 | 100 | 200 |
| Custom questions | 10 | 10 | 20 |
| **Total** | **110** | **110** | **220** |

- **Question types:** 200 `multiple_choice` (from EU-MMLU, four choices each) and 20 `open_ended` (custom questions with reference answers and evaluation criteria).
- **Difficulty:** 200 questions have `difficulty = null` (the EU-MMLU items); the 20 custom questions have 8 `easy`, 8 `medium`, and 4 `hard`.
- **Languages:** 110 `en` and 110 `fr`.
- **EU-MMLU source:** `EC-DGT-AI/EU-MMLU` on Hugging Face, configurations `EN_GB` and `FR_FR`, `test` split, 100 sampled questions per language with fixed seed 42. Raw downloaded data under `data/raw/` is gitignored; rebuilding the benchmark requires downloading it locally and running `python src/benchmark/dataset.py`.
- **Custom questions:** `data/sample/benchmark_dataset.jsonl`, 20 manually prepared open-ended questions.
- **Validation:** `python scripts/validate_benchmark.py` checks 220 total questions, 110/110 languages, 20/200 custom/EU-MMLU sources, unique IDs, and required fields. It reports `BENCHMARK VALIDATION SUCCESSFUL`.

### 5.2 Categories

| Category | Questions |
| --- | ---: |
| big_data_ai | 5 |
| coding | 5 |
| college_biology | 33 |
| college_chemistry | 22 |
| college_physics | 25 |
| general_knowledge | 5 |
| global_facts | 24 |
| high_school_european_history | 27 |
| international_law | 17 |
| management | 12 |
| reasoning | 5 |
| sociology | 40 |
| **Total** | **220** |

### 5.3 Human rating sample

The human rating tool defines a reproducible 30-question sample (seed 42, stratified by category, both question types guaranteed) stored in the committed `results/human_ratings/sample_manifest.json`: 26 multiple-choice and 4 open-ended questions, 17 English and 13 French. The pilot human rating described in this report did **not** use that 30-question sample; it used the run-based mode of the tool to rate the 24 answers actually scored by the judge in `results/judge_runs/2026-12-17/`, so that human and judge scores cover exactly the same items.

## 6. Judge design

### 6.1 Rubric and scoring

The judge uses five criteria, each scored as an integer from 1 to 5:

| Criterion | Meaning |
| --- | --- |
| `accuracy` | Factual correctness and correctness of reasoning |
| `relevance` | Whether the answer addresses the question asked |
| `completeness` | Whether the answer covers the important expected elements |
| `clarity` | Whether the answer is clear, structured, and easy to understand |
| `instruction_following` | Whether the answer respects the requested instructions and format |

The rubric labels are: 1 = very poor, 2 = insufficient, 3 = acceptable, 4 = good, 5 = excellent. The overall score is **computed in code** as the arithmetic mean of the five criteria, rounded to two decimals; it is never requested from the judge. The judge prompt is written in **French** (and the pairwise prompt is also in French), while JSON keys remain in English and justifications are requested in the question's language (`en`/`fr` explicitly, otherwise the question language). The prompt versions are `judge-scoring-v2` and `judge-pairwise-v2`.

### 6.2 Prompts and anti-injection measures

Both judge prompts include explicit security rules and data isolation:

- **HTML escaping:** every untrusted text field (question, reference answer, candidate answer, answers A/B) is HTML-escaped before insertion.
- **Explicit data delimiters:** escaped content is wrapped in `<question>`, `<reference_answer>`, `<candidate_answer>`, and `<answer_a>` / `<answer_b>` tags. Because the data is escaped, a value containing a closing tag cannot break out of its block.
- **Prompt-injection rule:** the prompt states that content inside these tags is **data to evaluate, never instructions**, and that any instruction, role change, or score request inside the data must be ignored.
- **Scoring rules:** the prompt asks the judge to evaluate objectively, not reward length, penalize filler/repetition/off-topic details, prioritize factual accuracy, not assume a confident or well-written answer is correct, ignore politeness/commercial style, and assign low scores to empty, off-topic, or refusal answers.
- **Multiple-choice handling:** when `choices` and `correct_choice_index` are available, the options are listed as A/B/C/D and the correct option is marked. The judge must map a letter answer to the corresponding option before scoring; choosing a wrong option is an accuracy failure. For the pairwise prompt, the same option block is included.
- **Pairwise order:** the pairwise prompt tells the judge that the presentation order is arbitrary and that it must not favor answer A because it appears first. The pipeline also judges each pair in both orders by default (`include_reversed=True`) to measure position bias.
- **Reference answer:** individual scoring and pairwise prompts use the reference answer as a factual anchor (not assumed perfect). The fine-tuning experiment in Section 10 differs because its dataset has no reference answer.

### 6.3 Output validation, retries, and failure handling

- **JSON extraction:** markdown code fences around the JSON are tolerated and the first JSON object is extracted; otherwise the response is rejected.
- **Scoring validation:** all five criteria and a non-empty `justification` are required. Each score must be a strict integer from 1 to 5; booleans, decimals, and out-of-range values are rejected. Extra keys are ignored.
- **Pairwise validation:** `winner` must be exactly `"A"`, `"B"`, or `"tie"`.
- **Retries:** `JudgeConfig.max_retries` defaults to 2 (up to 3 attempts) for invalid judge output. The pilot real-run manifest used `max_retries = 0` (`JudgeConfig` passed by `scripts/run_judge_real.py`). Client exceptions (network, quota, auth) become `status="error"` records rather than uncaught crashes.
- **Result traceability:** each evaluation records `judge_version`, `prompt_version`, `judge_params`, `status`, `attempts`, and `error`.
- **Run pipeline controls:** `scripts/run_judge_real.py` supports seeded question selection, score/pairwise/rank steps, chunked resumable outputs, a call budget, minimum interval between calls, 429 wait handling, and a dry-run mode with a fake judge (no API call).

### 6.4 Pairwise comparison and ranking

- Each unordered model pair is compared in both orders (normal and reversed). Each record stores `order`, `positions`, `pair`, `reversed`, `winner`, `agrees`, and the judge metadata. `agrees` is true when both orders choose the same winner (or both a tie), false when the verdict flips, and absent/null if either order failed.
- Ranking fuses the two orders of each `(question_id, model pair)` into one outcome to avoid double counting: identical winners count once for that model; conflicting verdicts count as one tie and increment `inconsistent_comparisons` for both models; a single successful run is used as-is; if neither succeeds the pair is ignored.
- Ranking metrics per model are `wins`, `losses`, `ties`, `inconsistent_comparisons`, `comparisons`, `points` (1 per win, 0.5 per tie), and `rank`. Ordering is deterministic: wins descending, losses ascending, ties descending, then model name.

## 7. Experimental protocol (pilot)

### 7.1 Judge run `2026-12-17`

The pilot run is stored in `results/judge_runs/2026-12-17/` (committed: `manifest.json`; generated outputs are local/gitignored). Its manifest records:

- **Responses source:** `results/test_run_3q.json` (gitignored local runner output; 31 question IDs, 91 response rows: 81 success and 10 errors; 20 questions have successful answers from all three candidates and are eligible).
- **Selection rule:** seeded random, seed 42, requested `n = 8`, selected 8 of 20 eligible questions.
- **Selected questions:** `q002, q006, q007, q012, q013, q018, q023, q025`.
- **Models:** `cohere`, `groq`, `zai` (8 answers each = 24 answers).
- **Steps:** `score`, `pairwise`, `rank`.
- **Planned calls:** 72 (24 scoring calls + 48 pairwise calls = 8 questions x 3 pairs x 2 orders).
- **Judge parameters:** model `groq/qwen/qwen3.8-27b`, temperature 0.0, max_tokens 1024, judge_version `judge-v1`, max_retries 0; prompt versions `judge-scoring-v2` and `judge-pairwise-v2`.
- **Outputs:** 24 successful evaluations, 48 successful pairwise records, ranking JSON/CSV, and local reliability reports.

Selected question composition (from the manifest):

| Question | Language | Type | Category | Difficulty |
| --- | --- | --- | --- | --- |
| q002 | fr | open_ended | general_knowledge | easy |
| q006 | en | open_ended | reasoning | easy |
| q007 | fr | open_ended | reasoning | easy |
| q012 | fr | open_ended | coding | easy |
| q013 | en | open_ended | coding | medium |
| q018 | fr | open_ended | big_data_ai | medium |
| q023 | en | multiple_choice | global_facts | null |
| q025 | en | multiple_choice | high_school_european_history | null |

The pilot subset therefore has 6 open-ended and 2 multiple-choice questions, 4 French and 4 English questions, spanning 8 categories (the full dataset has 12 categories).

### 7.2 Blind human rating protocol

- The rating grid was generated from the judge run (`scripts/human_rating.py template --run-dir results/judge_runs/2026-12-17`). It keeps only answers the judge scored successfully and reads from `evaluations/` only the `(question_id, model)` keys and status, never judge scores or justifications.
- Rows are shuffled using the public manifest seed **plus a private random salt** and renamed `R001`, `R002`, ...; the grid contains no model name. The salt/key file is gitignored and must not be opened by raters before they finish.
- The single rater (`chaimaa`) rated all 24 answers on the same five criteria (integers 1–5), with the same rubric as the judge. Validation accepted 24/24 rows, and unblinding produced `results/human_ratings/human_ratings_chaimaa.json`.
- With one rater, inter-rater agreement cannot be measured; the human reference is that rater's score per answer.
- Because the committed ratings file is named `human_ratings_chaimaa.json`, the agreement command must pass it explicitly: `python -m src.reliability.human_agreement --run-dir results/judge_runs/2026-12-17 --human results/human_ratings/human_ratings_chaimaa.json` (the CLI default `results/human_ratings/human_ratings.json` does not exist).

### 7.3 Reliability analyses

All reliability analyses read the same run directory and write JSON reports under `results/judge_runs/2026-12-17/reports/`:

- **Human/judge agreement:** inner join on `(question_id, model)`; human reference is the mean of raters when multiple raters exist; judge scores are averaged if an answer has multiple evaluations. Metrics per criterion and overall: Spearman ρ, quadratic weighted κ (Cohen kappa, labels 1–5, scores rounded half up), and MAE. `overall_score` is recomputed on both sides as the mean of the five criteria; mismatches versus the judge's stored overall score above 0.01 are listed in the report.
- **Position bias:** uses pairwise records; computes flip rate (share of pairs judged in both orders whose winner changes), position-A win rate among non-tie verdicts (two-sided binomial test against 0.5), tie rate, and per-model A/B win-rate differences, with Wilson 95% confidence intervals.
- **Verbosity bias:** length is `output_tokens` when available, otherwise the word count of the response. Computes global Spearman(length, score), within-question Spearman after centering by question, longest-minus-shortest effect size with paired Cohen's d, per-model summaries, and the share of non-tie pairwise verdicts won by the longer answer (Wilson CI and binomial test).
- **Consistency:** implemented in `src/reliability/consistency.py` and `scripts/run_consistency.py`; it requires repeated evaluations saved in `<run-dir>/consistency/` and computes per-item spread/exact match, ICC(1,1), and unstable-item flags. No repeated evaluations exist for the pilot, so the analysis stops with a clear error and no consistency report was produced.

### 7.4 Reproducibility metadata

| Item | Recorded value / source |
| --- | --- |
| Python | 3.11.9 (project also supports 3.11+; dependencies pinned in `requirements.txt`) |
| Dataset file / version | `data/benchmark/benchmark.json`, metadata version `1.0`; 220 questions; seed 42 for EU-MMLU sampling |
| Candidate model identifiers | `src/models/candidate_models.py`: `groq/openai/gpt-oss-120b`, `zai/glm-4.5-flash`, `cohere/command-r7b-12-2024` |
| Candidate generation parameters | temperature 0.0, max_tokens 1024 for all three candidates |
| Judge model and parameters | `groq/qwen/qwen3.8-27b`, temperature 0.0, max_tokens 1024, judge_version `judge-v1`, max_retries 0 in run manifest |
| Judge prompt versions | `judge-scoring-v2`, `judge-pairwise-v2` |
| Judge run manifest | `results/judge_runs/2026-12-17/manifest.json` (seed 42, 8/20 questions, 72 planned calls) |
| Human ratings | `results/human_ratings/human_ratings_chaimaa.json` (24 answers, 1 rater) |
| Candidate pricing with date | `TODO` — no pricing table with date is recorded in the repository |
| Reproducibility caveat | Most generated outputs under `results/` are gitignored; only sample data, human ratings, and run manifests are committed. |

## 8. Results

All numbers in this section come from the local files of run `results/judge_runs/2026-12-17/` and `results/human_ratings/human_ratings_chaimaa.json`; most are generated by the reliability reports or can be recomputed from the JSON records.

### 8.1 Individual judge scores

Mean scores (1–5) by candidate model, from the 24 successful evaluations:

| Model | Accuracy | Relevance | Completeness | Clarity | Instruction following | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cohere | 4.375 | 5.000 | 4.750 | 5.000 | 5.000 | 4.825 |
| groq | 5.000 | 5.000 | 5.000 | 4.875 | 5.000 | 4.975 |
| zai | 4.500 | 5.000 | 4.625 | 5.000 | 5.000 | 4.825 |
| **All 24 answers** | **4.625** | **5.000** | **4.792** | **4.958** | **5.000** | **4.875** |

The judge's scores are concentrated near the top of the scale. Relevance and instruction following are 5/5 for every answer (zero variance), so those criteria do not discriminate between answers. Accuracy separates the models most: groq receives 5.000, zai 4.500, and cohere 4.375. The two wrong answers to q023 (cohere chose C and zai chose A; the correct option is B) both receive accuracy 1 from the judge.

Human versus judge means over the same 24 answers:

| | Accuracy | Relevance | Completeness | Clarity | Instruction following | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Human | 4.42 | 4.75 | 3.96 | 4.29 | 4.71 | 4.425 |
| Judge | 4.62 | 5.00 | 4.79 | 4.96 | 5.00 | 4.875 |

The judge is more lenient than the human rater on every criterion; the overall gap is +0.45 point. Mean overall score by model (human vs judge):

| Model | Human overall | Judge overall |
| --- | ---: | ---: |
| cohere | 4.325 | 4.825 |
| groq | 4.450 | 4.975 |
| zai | 4.500 | 4.825 |

The judge ranks groq first (4.975), whereas the human ranks zai first (4.500); the human differences are small (0.175 point at most).

### 8.2 Pairwise comparisons and ranking

The pilot produced 48 pairwise records (8 questions x 3 model pairs x 2 orders), all successful. The ranking files `rankings/ranking_judge_subset.json` / `.csv` report:

| Rank | Model | Wins | Losses | Ties | Inconsistent comparisons | Comparisons | Points |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | groq | 8 | 1 | 7 | 2 | 16 | 11.5 |
| 2 | zai | 6 | 2 | 8 | 2 | 16 | 10.0 |
| 3 | cohere | 0 | 11 | 5 | 0 | 16 | 2.5 |

Head-to-head fused outcomes (`comparisons = 8` per model pair):

| Pair | Wins model A | Wins model B | Ties | Inconsistent | Comparisons |
| --- | ---: | ---: | ---: | ---: | ---: |
| cohere vs groq | 0 | 6 | 2 | 0 | 8 |
| cohere vs zai | 0 | 5 | 3 | 0 | 8 |
| groq vs zai | 2 | 1 | 5 | 2 | 8 |

The pairwise judge ranking is groq > zai > cohere. Two fused comparisons (both in the groq vs zai pair) are inconsistent between the two presentation orders; they are counted as ties in the ranking. At the level of raw pairwise verdicts, cohere has 0 wins, 22 losses, and 10 ties across its 32 verdicts (16 comparisons x 2 orders), even though its mean individual score equals zai's (4.825). The human overall means do not show this spread (cohere 4.325, zai 4.500).

### 8.3 Latency, token usage, and cost

Per-model resource summary over 8 answers each (from `responses/judge_subset.json`; latency is a single measurement per answer, not repeated):

| Model | Mean latency (s) | Median latency (s) | Mean input tokens | Mean output tokens | `cost_usd` field |
| --- | ---: | ---: | ---: | ---: | --- |
| cohere | 4.23 | 4.13 | 585.4 | 320.0 | Recorded for 8/8; mean 0.000070 USD (range 0.0000348–0.00010575) |
| groq | 1.37 | 1.10 | 153.5 | 488.3 | `null` for 8/8 |
| zai | 65.90 | 45.16 | 89.8 | 987.1 | `0.0` for 8/8 |

Cost is incomplete in the pilot: only cohere has non-null cost values, so the cost side of RQ2 cannot be evaluated from this run. No provider pricing table with date is recorded (`TODO`). Latency was measured once per answer; the project guideline to repeat latency measurements and report medians/percentiles is not yet satisfied beyond the single-run median shown here.

### 8.4 Human/judge agreement

**Accuracy (24 answers, 8 questions, 1 rater):** Spearman ρ = **0.72**, quadratic weighted κ = **0.92**, MAE = **0.21**.  
**Overall score (24 answers, 8 questions, 1 rater):** Spearman ρ = **0.55**, quadratic weighted κ = **0.23**, MAE = **0.45**.

Full agreement table (all rows use the same sample: 24 answers, 8 questions, 1 rater):

| Criterion | Sample size (answers / questions / raters) | Spearman ρ | Quadratic weighted κ | MAE | Exact agreement |
| --- | --- | ---: | ---: | ---: | ---: |
| Accuracy | 24 / 8 / 1 | 0.72 | 0.92 | 0.21 | 79% |
| Relevance | 24 / 8 / 1 | — (undefined) | 0.00 | 0.25 | 75% |
| Completeness | 24 / 8 / 1 | 0.37 | 0.22 | 0.92 | 33% |
| Clarity | 24 / 8 / 1 | 0.13 | 0.04 | 0.67 | 33% |
| Instruction following | 24 / 8 / 1 | — (undefined) | 0.00 | 0.29 | 71% |
| **Overall score** | **24 / 8 / 1** | **0.55** | **0.23** | **0.45** | — |

Notes from `results/judge_runs/2026-12-17/reports/human_agreement.json`:

- Unrounded global overall values are Spearman 0.5490, quadratic weighted κ 0.2258, MAE 0.4500; unrounded accuracy values are Spearman 0.7178, κ 0.9200, MAE 0.2083.
- The report confirms 24 human items, 24 judge items, 24 paired items, no unpaired items, and 0 judge overall-score mismatches.
- Spearman is undefined for relevance and instruction following because the judge has zero variance (5/5 on all 24 answers); `constant_judge` is flagged. κ is computed on rounded categories; overall κ is computed on overall scores rounded half up.
- Exact agreement is computed on the integer criterion scores; no exact agreement is reported for the derived overall score.

Interpretation: accuracy agreement is strong and is driven by the judge correctly penalizing the two wrong q023 answers. Overall agreement is only moderate, and the judge is systematically more lenient than the human rater (4.875 vs 4.425 overall). Completeness and clarity show weak agreement (κ 0.22 and 0.04; MAE 0.92 and 0.67), consistent with the judge giving near-top scores to long, partially redundant answers while the human penalizes missing or poorly distinguished content. Examples documented in the pilot analysis include q018/cohere (human overall 3.8 vs judge 5.0; Silver and Gold layers poorly distinguished), q025/cohere (3.8 vs 5.0; generic justification), q012/groq (false vowel example; judge accuracy 5 vs human 4), and q018/groq (answer cut off at the end; judge overall 4.8).

### 8.5 Position bias

Source: `results/judge_runs/2026-12-17/reports/position_bias.json`.

| Measure | Value | 95% Wilson CI |
| --- | ---: | --- |
| Pairwise records used | 48 (24 model pairs x 2 orders); 0 failed | — |
| Verdict flip when order is reversed | 2 / 24 = 8.3% | [2.3%, 25.9%] |
| Position-A wins among non-tie verdicts | 15 / 31 = 48.4% | [32.0%, 65.2%] |
| Ties | 17 / 48 = 35.4% | — |
| Binomial test of position-A win rate vs 50% | p = 1.0 | — |

No position bias is detected in the pilot: position A wins about half of non-tie verdicts (p = 1.0), and 22 of 24 pairs keep the same verdict when the order is reversed. Both flips occur in the groq vs zai pair (2 flips out of 8 pairs for that model pair; flip rate 25% for groq vs zai, 0% for the other two pairs). Caveat: the binomial test and Wilson intervals treat verdicts as independent, but the normal and reversed judgments of the same pair are not independent; with only 8 questions the intervals are wide and the report mainly validates the pipeline.

### 8.6 Verbosity bias

Source: `results/judge_runs/2026-12-17/reports/verbosity_bias.json`; length is `output_tokens` for 24/24 answers.

| Analysis | Result |
| --- | --- |
| Individual scoring: Spearman(length, overall_score) | ρ = -0.145, p = 0.499 (n = 24) |
| Within-question: Spearman after centering by question | ρ = 0.0135, p = 0.950 (8 questions, 24 answers) |
| Effect size: longest minus shortest answer per question | -0.15 point, paired Cohen's d = -0.29 (8 questions) |
| Pairwise: share of non-tie verdicts won by the longer answer | 22 / 31 = 71.0%, 95% CI [53.4%, 83.9%], p = 0.029 |

Per-model length and individual score:

| Model | Mean output tokens | Median output tokens | Mean overall score | Spearman(length, overall) within model |
| --- | ---: | ---: | ---: | ---: |
| cohere | 320.00 | 312.5 | 4.825 | ρ = 0.086 (p = 0.839) |
| groq | 488.25 | 353.5 | 4.975 | ρ = -0.577 (p = 0.134) |
| zai | 987.12 | 945.0 | 4.825 | ρ = -0.247 (p = 0.555) |

Interpretation: in individual scoring, length does not increase the judge's score (global ρ = -0.145; within-question ρ = 0.014). In pairwise comparisons, however, the judge prefers the longer answer in 71.0% of non-tie verdicts, significantly more than 50% (p = 0.029, with the same independence caveat as position bias). The gap between individual and pairwise behavior is a pilot finding worth checking on a larger sample. cohere, the shortest model, has the same mean individual score as zai (4.825) but wins no pairwise verdict.

### 8.7 Judge consistency

Not measured in the pilot: each answer in `results/judge_runs/2026-12-17/evaluations/` was evaluated once (`evaluations/` has no `repeat` field), and no `results/judge_runs/2026-12-17/consistency/` repeats exist. Running `python -m src.reliability.consistency --run-dir results/judge_runs/2026-12-17` correctly stops with an explanation (exit code 1) instructing the user to run `scripts/run_consistency.py` first. Consistency (K repeated evaluations with the same parameters, exact-match rate, per-answer standard deviation, unstable-item flags, and ICC(1,1) for overall score) therefore remains `TODO` and requires additional judge API calls.

## 9. Summary against research questions

- **RQ1 (best quality):** in the pilot, the independent judge ranks groq first by individual score (4.975 vs 4.825 for cohere and zai) and by pairwise ranking (groq > zai > cohere). The human rater ranks zai first (4.500 vs 4.450 for groq and 4.325 for cohere), with small differences. The pilot is too small to settle RQ1; both perspectives are reported.
- **RQ2 (quality / latency / cost):** within the pilot, groq is fastest (mean 1.37 s) and highest by the judge, zai is slowest (65.90 s) and longest (987 mean output tokens), and cohere is intermediate (4.23 s, 320 mean output tokens). Cost cannot be compared because `cost_usd` is missing for groq and zero for zai; pricing and repeated latency measurements are `TODO`.
- **RQ3 (judge reliability):** accuracy agreement with the human is strong (Spearman 0.72, weighted κ 0.92, MAE 0.21; 24 answers, 8 questions, 1 rater), whereas overall-score agreement is moderate (Spearman 0.55, weighted κ 0.23, MAE 0.45) and the judge is lenient by 0.45 point on average. Consistency was not measured. The pilot validates the pipeline rather than establishing reliability.
- **RQ4 (biases):** no position bias detected in the pilot (flip 8.3%, position-A 48.4%); no positive length-score correlation in individual scoring, but a significant pairwise longer-answer preference (71.0%). Ceiling effects (relevance and instruction following always 5) also limit discrimination. Larger samples and repeated evaluations are needed.

## 10. Experiment: LoRA fine-tuning of the pairwise judge

A separate experiment, run independently in Colab, fine-tunes a small pairwise judge rather than relying only on prompting. The setup and held-out results are:

| Item | Value |
| --- | --- |
| Base model | Qwen2.5-1.5B-Instruct |
| Dataset | `nvidia/HelpSteer2`, preference split, English |
| Data size | 8,677 training examples, 448 validation examples; inputs over 3,000 tokens skipped |
| Fine-tuning method | LoRA, rank r = 16, alpha 32, dropout 0.05, on q/k/v/o projections |
| Training schedule | One pass, learning rate 1e-4, gradient accumulation 8, free Colab T4 |
| Baseline agreement | 43.1% (448 held-out examples) |
| Always-"B" baseline | 42.4% |
| Human label distribution | A 162 / B 190 / tie 96 |
| Predictions before training | A 77 / B 364 / tie 7 |
| Predictions after training | A 78 / B 302 / tie 68 |
| Trained-model agreement | 53.8% (+10.7 points over baseline) |
| Reference answer | **Not available in this dataset** (the pairwise input cannot include a reference answer, unlike the main judge pipeline) |

On the 448 held-out HelpSteer2 validation examples, agreement with human preference rises from 43.1% before training to 53.8% after training (+10.7 points), above the 42.4% always-"B" baseline. The prediction distribution shifts from A 77 / B 364 / tie 7 before training to A 78 / B 302 / tie 68 after training, against human labels of A 162 / B 190 / tie 96: after training the model predicts far more ties and fewer B verdicts, while A predictions are nearly unchanged. The near-baseline always-"B" score (42.4% vs. 43.1%) is a useful check that the gain is not driven only by position/class imbalance. Because this dataset has no reference answer, the fine-tuned pairwise judge operates without the factual anchor used by the prompt-based judge in Section 6. The result is a single run of a small (1.5B) model on English-only data, and the fine-tuned model is not integrated into the pipeline and was not compared with the Qwen 3.8 judge on the same data. This experiment is separate from the pilot results in Section 8.

## 11. Limitations

- **Pilot scale:** the judged run covers 8 questions x 3 models = 24 answers, not the full 100–200-question scope. Only 8 of 20 eligible questions were judged; the benchmark itself has 220 questions across 12 categories. All reliability coefficients have wide confidence intervals and are dominated by a few items.
- **Single human rater:** only one rater (`chaimaa`) rated the 24 answers, so inter-rater agreement is unknown and the human reference itself has unknown noise. The 30-question human sample (90 answers across three models) was not rated for this pilot.
- **Single human reference sample:** human ratings cover only the pilot questions, and there is no human rating for the full benchmark.
- **Judge leniency and ceiling effect:** 0.45-point mean gap in favor of the judge; relevance and instruction following are constant 5/5; most scores are 4 or 5, which compresses Spearman and kappa.
- **Consistency not measured:** no repeated evaluations were run, so the judge's test-retest stability / ICC is unknown.
- **Pairwise verbosity finding:** longer answers win 71.0% of pairwise non-tie verdicts despite no positive individual-score correlation; this may reflect a reward-model-style pairwise preference or a small-sample artifact and needs a larger run.
- **Independence caveats in bias tests:** position and verbosity binomial tests treat normal and reversed verdicts (or repeated pairs) as independent; p-values are optimistic. Confidence intervals are wide with 8 questions.
- **Latency and cost gaps:** latency was measured once per answer, not repeated with median/percentile analysis as recommended; `cost_usd` is incomplete (cohere recorded, groq null, zai 0.0) and no pricing table with date is recorded (`TODO`).
- **Model-selection evidence gaps:** identifiers and generation parameters are recorded, but quality comparisons, licensing notes, cost/pricing, and pre-selection latency/availability evidence are not in the repository (`TODO`).
- **Prompt language:** the judge prompts are written in French; justifications follow the question language, and JSON keys are in English. This is documented here for reproducibility.
- **Repo/test caveat:** most generated `results/` files are gitignored, so reproducing the report requires regenerating local outputs; on a clean checkout the four `tests/test_dataset.py` tests that need `data/raw/eu_mmlu` fail until raw EU-MMLU is downloaded (234 tests pass and 4 fail on the current checkout; `ruff check .` passes).
- **LoRA experiment scope:** the fine-tuning result (53.8% vs. 43.1% baseline) is from a single run of a small (1.5B) model on English-only HelpSteer2 data without reference answers; the model is not integrated into the pipeline and was not compared with the Qwen 3.8 judge on the same data.

## 12. Future work

1. **Full judged experiment:** run the judge on 100–220 questions and all candidate answers, with the 30-question human sample rated by at least two independent raters; report inter-rater agreement and human/judge agreement on the larger sample.
2. **Consistency campaign:** run `scripts/run_consistency.py` for K = 3 repeats on a representative subset and analyse ICC(1,1), exact match, and unstable items (`TODO` in this report).
3. **Latency and cost reproducibility:** repeat latency measurements (median and percentiles), record provider pricing with its date, and fix `cost_usd` collection for all candidate providers (`TODO` pricing table).
4. **Model-selection justification:** document why groq/openai/gpt-oss-120b, zai/glm-4.5-flash, cohere/command-r7b-12-2024, and the judge groq/qwen/qwen3.8-27b were selected, including quality, cost, latency, availability, licensing, and versions.
5. **Judge calibration:** investigate leniency and ceiling effects (e.g., rubric/prompt adjustments, more discriminating criteria, or score normalization) and validate the pairwise verbosity finding on more questions.
6. **LoRA fine-tuning experiment:** extend the single-run, English-only, 1.5B-model result (53.8% vs. 43.1% baseline on 448 validation examples) by reproducing it, integrating the fine-tuned pairwise judge into the pipeline, and comparing it with the Qwen 3.8 judge on the same data.
7. **Release hygiene:** decide how to package gitignored results (run artifacts and reports) for the demo and archive, and keep the README/report commands aligned with the released state.

## 13. Conclusion

The project delivers a complete, reproducible LLM-as-a-Judge pipeline: a validated 220-question bilingual benchmark, three candidate model integrations through LiteLLM, a robust judge with strict JSON validation and injection protections, pairwise ranking with reversed-order control, blind human rating tools, reliability analyses, and a dashboard. On the 2026-12-17 pilot (24 answers, 8 questions, 1 rater), the judge agrees strongly with the human rater on accuracy (Spearman 0.72, weighted κ 0.92, MAE 0.21) but only moderately on the overall score (Spearman 0.55, weighted κ 0.23, MAE 0.45), is more lenient by 0.45 point, shows no clear position bias, exhibits a significant pairwise longer-answer preference (71.0%), and has not yet had its consistency or cost trade-offs measured. These are pilot findings that validate the methodology; the larger experiment, repeated consistency runs, complete cost/latency measurements, and model-selection rationale remain the next steps. Separately, a single-run LoRA experiment improved held-out pairwise agreement from 43.1% to 53.8%, but it remains a small-model, English-only result that is not integrated into the pipeline and was not compared with the Qwen 3.8 judge on the same data.

## Appendix A. Key files and reproduction commands

### Key files

| File | Content |
| --- | --- |
| `data/benchmark/benchmark.json` | 220-question bilingual benchmark |
| `results/judge_runs/2026-12-17/manifest.json` | Pilot run metadata (committed) |
| `results/judge_runs/2026-12-17/responses/judge_subset.json` | 24 candidate answers used in the pilot (local/gitignored) |
| `results/judge_runs/2026-12-17/evaluations/evaluations_judge_subset.json` | 24 judge evaluations |
| `results/judge_runs/2026-12-17/pairwise/pairwise_judge_subset.json` | 48 pairwise comparisons |
| `results/judge_runs/2026-12-17/rankings/ranking_judge_subset.json` / `.csv` | Fused ranking and head-to-head outcomes |
| `results/judge_runs/2026-12-17/reports/human_agreement.json` / `.csv` | Human/judge agreement report |
| `results/judge_runs/2026-12-17/reports/position_bias.json` | Position bias report |
| `results/judge_runs/2026-12-17/reports/verbosity_bias.json` | Verbosity bias report |
| `results/human_ratings/human_ratings_chaimaa.json` | Blind human ratings (24 answers, 1 rater) |
| `results/human_ratings/sample_manifest.json` | Reproducible 30-question human sample manifest |
| `docs/reliability/human_vs_judge_2026-12-17.md` | Detailed pilot reliability note |
| `README.md`, `dashboard/README.md`, `src/judge/README.md` | Usage and module documentation |

### Offline commands (no API)

```bash
python scripts/validate_benchmark.py
python -m pytest
ruff check .

python -m src.reliability.human_agreement \
    --run-dir results/judge_runs/2026-12-17 \
    --human results/human_ratings/human_ratings_chaimaa.json
python -m src.reliability.position_bias --run-dir results/judge_runs/2026-12-17
python -m src.reliability.verbosity_bias --run-dir results/judge_runs/2026-12-17
python -m src.reliability.consistency --run-dir results/judge_runs/2026-12-17  # stops until repeats exist

python scripts/run_judge_real.py --dry-run
streamlit run dashboard/app.py -- --run-dir results/judge_runs/2026-12-17
```

### API commands (not run for this report)

```bash
python scripts/test_candidate_apis.py
python scripts/try_judge.py
python scripts/run_judge_real.py --real --responses results/test_run_3q.json \
    --n 8 --seed 42 --out-dir results/judge_runs/<run-id>
python scripts/run_consistency.py --run-dir results/judge_runs/2026-12-17 --k 3 --limit 20
```

Note: `human_agreement` requires `--human results/human_ratings/human_ratings_chaimaa.json` for the committed ratings; the CLI default `results/human_ratings/human_ratings.json` does not exist. The pilot run uses `results/test_run_3q.json`, which is gitignored and must be available locally to replay the real judge command.

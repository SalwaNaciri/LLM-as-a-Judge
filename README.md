# LLM-as-a-Judge

Benchmark of three candidate LLMs evaluated by a separate LLM judge. The project sends the same questions to three models, records latency, token usage, and cost, then has a judge score the answers on five criteria and compare them pairwise. It also studies the reliability of the judge (human agreement and bias analysis) and presents the results in a Streamlit dashboard.

**Current results are a pilot:** the saved judge run covers 8 questions x 3 models (24 answers) with one human rater. See [Results](#results-pilot) and the limitations below.

## Pipeline overview

```
Dataset (220 questions)
   |
   v
Model Runner
   - unified LLM client (litellm)
   - three candidate models
   |
   v
Judge
   - 5-criteria scoring -> JSON validation -> automatic evaluation
   - pairwise comparison -> win/loss/tie ranking
   |
   v
Reliability analysis
   - human/judge agreement, position bias, verbosity bias, consistency
   |
   v
Streamlit dashboard
```

## Repository structure

- `data/benchmark/benchmark.json` — 220 benchmark questions and reference answers (200 multiple choice from EU-MMLU, 20 custom open-ended; 110 English / 110 French; 12 categories). Raw EU-MMLU data under `data/raw/` is gitignored.
- `src/models/` — candidate model configuration, unified LiteLLM client, and candidate model helper.
- `src/benchmark/` — benchmark dataset builder and runner with latency, token usage, cost, and error handling.
- `src/judge/` — scoring prompts and rubric, JSON validation, automatic evaluator, pairwise comparison, and ranking. See `src/judge/README.md`.
- `src/reliability/` — blind human rating tool, human/judge agreement, position bias, verbosity bias, consistency, and run-directory helpers.
- `dashboard/` — Streamlit dashboard reading one judge run. See `dashboard/README.md`.
- `scripts/` — command-line scripts: dataset validation, API connectivity test, judge runs, human rating, and consistency runs.
- `docs/` — dataset documentation and reliability reports/methodology (`docs/reliability/`).
- `tests/` — pytest suite (fake clients, no network calls).
- `results/` — responses, judge runs, human ratings, and reports. Most generated files are gitignored; committed examples include `results/responses/sample_responses.json`, `results/human_ratings/sample_manifest.json`, `results/human_ratings/human_ratings_chaimaa.json`, and judge-run `manifest.json` files.

## Team and responsibilities

- **Hiba** — Data & Model Runner: dataset (#4), unified LLM client (#5), candidate models (#6), benchmark runner (#7).
- **Salwa** — LLM Judge: rubric (#8), JSON validation (#9), automatic evaluator (#10), pairwise comparison (#11), ranking (#12), LoRA fine-tuning experiment ([finetuning/](finetuning/README.md)).
- **Chaimaa** — Reliability & Dashboard: human rating tool (#20), human/judge agreement (#22), position bias (#23), verbosity bias (#24), consistency (#25), Streamlit dashboard (#26).

## Setup

Python 3.11+ (the project has been run with Python 3.11.9).

```bash
python -m venv .venv

# Git Bash on Windows
source .venv/Scripts/activate

# PowerShell on Windows
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt

# Git Bash / Linux / macOS
cp .env.example .env

# PowerShell
Copy-Item .env.example .env
```

Fill in `.env`: `GROQ_API_KEY`, `ZAI_API_KEY`, and `COHERE_API_KEY` for the three candidate models, and `JUDGE_MODEL` (a LiteLLM model identifier distinct from the candidate models). Optional judge settings are `JUDGE_REASONING_EFFORT` and `JUDGE_JSON_MODE`. `DATABASE_URL` and `LOG_LEVEL` are present in `.env.example`; the current pipeline stores results as JSON/CSV and does not use a database. Never commit `.env` or real keys.

## Commands

All commands run from the repository root with the virtual environment activated. Commands marked "API" call paid or rate-limited services.

### Dataset and tests (no API)

```bash
python scripts/validate_benchmark.py          # validate data/benchmark/benchmark.json
python -m pytest                              # test suite, fake clients only
ruff check .                                  # lint
```

To rebuild the dataset, download EU-MMLU first as described in `docs/dataset.md`, then run `python src/benchmark/dataset.py`. Some tests in `tests/test_dataset.py` require the gitignored `data/raw/eu_mmlu/{EN_GB,FR_FR}` files and fail on a clean checkout without them.

### Candidate models and judge (API)

```bash
python scripts/test_candidate_apis.py         # live connectivity check for the three candidates

python scripts/try_judge.py                   # judge the 6 synthetic sample answers
python scripts/run_judge_real.py --dry-run    # plan a judge run offline, no API call
python scripts/run_judge_real.py --real --responses results/test_run_3q.json \
    --n 8 --seed 42 --out-dir results/judge_runs/<run-id>
```

The benchmark runner has no CLI entry point; use `run_benchmark_file()` from `src/benchmark/runner.py` to generate candidate responses (for example `results/responses/benchmark_responses.json`). `scripts/run_judge_real.py` reads `JUDGE_MODEL` from `.env`; by default it expects `results/test_run_3q.json` (gitignored) and writes a run directory under `results/judge_runs/`. The pilot run on `2026-12-17` used 8 questions x 3 models = 24 answers, 24 evaluations, and 48 pairwise comparisons.

### Human reference and reliability (mostly offline)

```bash
# Blind human rating (see docs/reliability/human_rating.md for the full protocol)
python scripts/human_rating.py sample
python scripts/human_rating.py template --run-dir results/judge_runs/2026-12-17
python scripts/human_rating.py validate results/human_ratings/ratings_*.csv
python scripts/human_rating.py unblind results/human_ratings/ratings_*.csv

# Reliability reports (offline, read one run directory)
python -m src.reliability.human_agreement --run-dir results/judge_runs/2026-12-17 \
    --human results/human_ratings/human_ratings_chaimaa.json
python -m src.reliability.position_bias --run-dir results/judge_runs/2026-12-17
python -m src.reliability.verbosity_bias --run-dir results/judge_runs/2026-12-17
python -m src.reliability.consistency --run-dir results/judge_runs/2026-12-17
```

`human_agreement` defaults to `--human results/human_ratings/human_ratings.json` (the default output of `human_rating.py unblind`). The committed ratings for the `2026-12-17` pilot are in `results/human_ratings/human_ratings_chaimaa.json`, so pass that path with `--human`; without it the command fails with a missing-file error. Each analysis writes its report under `<run-dir>/reports/`. `consistency` requires repeated evaluations; the pilot has none, so the command stops with an explanatory error until `scripts/run_consistency.py` (API) is run.

### Dashboard

```bash
streamlit run dashboard/app.py -- --run-dir results/judge_runs/2026-12-17
```

The dashboard reads only local files of one judge run (`responses/` and `evaluations/` required; `pairwise/`, `rankings/`, `reports/` optional) and makes no network call, except the **Test en direct** section, which calls the models and the judge with the keys from `.env`. Generated reports and run outputs are gitignored, so generate them locally (commands above) before opening the dashboard. See `dashboard/README.md`.

## Results (pilot)

Saved run: `results/judge_runs/2026-12-17/` (run manifest committed, generated outputs local/gitignored). Candidate models: `groq/openai/gpt-oss-120b`, `zai/glm-4.5-flash`, `cohere/command-r7b-12-2024`. Judge: `groq/qwen/qwen3.8-27b`, `judge-v1`, prompt versions `judge-scoring-v2` / `judge-pairwise-v2`, temperature 0.0.

- **Scale:** 8 questions x 3 models = 24 answers, 24 evaluations, 48 pairwise comparisons (each pair in both orders). Human ratings: 24 answers by 1 rater (`chaimaa`), 24/24 paired with judge scores.
- **Human/judge agreement (overall):** Spearman ρ = 0.549, quadratic weighted κ = 0.226, MAE = 0.450. Accuracy: ρ = 0.718, κ = 0.920, MAE = 0.208. Completeness κ = 0.220; clarity κ = 0.035. Relevance and instruction following have undefined Spearman because the judge gives 5/5 to every answer.
- **Position bias:** flip rate 2/24 = 8.3%; position-A win rate 15/31 = 48.4% (binomial p = 1.0); tie rate 35.4%.
- **Verbosity bias:** global Spearman(length, overall_score) ρ = -0.145; within-question ρ = 0.014; in pairwise comparisons the longer answer wins 22/31 = 71.0% (p = 0.029).
- **Consistency:** not measured (no repeated evaluations in the pilot run).

See `docs/reliability/human_vs_judge_2026-12-17.md` for tables and interpretation.

## LoRA fine-tuning experiment (pairwise judge)

A separate experiment, not integrated into the pipeline: `Qwen2.5-1.5B-Instruct` fine-tuned with LoRA on `nvidia/HelpSteer2` preference data (English).

| Model | Agreement with human preference (448 validation examples) |
|---|---|
| Always answer "B" | 42.4% |
| Before fine-tuning | 43.1% |
| After fine-tuning | **53.8%** (+10.7 points) |

Single run, no reference answer, not compared with the main judge. See [finetuning/README.md](finetuning/README.md).

## Limitations

- **Pilot sample only.** The judged run has 8 questions and 24 answers, and only 1 human rater; the full 100–200-question judged experiment was not run. Coefficients have wide confidence intervals; agreement is a pipeline validation, not a definitive reliability estimate.
- **Cost is incomplete.** In the pilot responses `cost_usd` is populated for cohere, `null` for groq, and `0.0` for zai, so cost comparisons are not yet usable.
- **Consistency is not measured.** Measuring it requires repeated judge calls (`scripts/run_consistency.py`).
- **Most results are not committed.** `results/` is largely gitignored; reproduce them locally with the commands above. The committed files are sample data, human ratings, and run manifests.

## Workflow rules

- `develop` is the integration branch: feature branch → PR → `develop`; `main` only receives stable releases from `develop`.
- One branch per issue: `feature/<issue#>-<short-name>`. Branches covering several issues or none use a descriptive name (for example `docs/project-readme`); link issues in the PR with "Closes #n".
- PRs are reviewed by another team member before merging.
- Conventional commits: `feat:`, `fix:`, `docs:`, `chore:`, `style:`, `test:`.
- No API keys committed; use `.env` locally and `.env.example` as the template.

## Documentation

- `docs/dataset.md` — dataset source, schema, and reproducibility.
- `docs/reliability/human_rating.md` — blind human rating protocol.
- `docs/reliability/human_agreement.md` — human/judge agreement methodology and command.
- `docs/reliability/position_bias.md`, `verbosity_bias.md`, `consistency.md` — reliability analyses.
- `docs/reliability/human_vs_judge_2026-12-17.md` — pilot results and interpretation.
- `src/judge/README.md` — judge module reference.
- `dashboard/README.md` — dashboard usage and data sources.

Progress and issues are tracked on [GitHub](https://github.com/SalwaNaciri/LLM-as-a-Judge/issues).

## Benchmark runner documentation

See `docs/runner.md` for benchmark runner commands, question sampling, model selection, resume behavior, call budgets, and API usage warnings.

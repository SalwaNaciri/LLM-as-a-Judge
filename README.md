# LLM-as-a-Judge

Benchmark of three candidate LLMs evaluated by a separate LLM judge. The project sends the same questions to three models, records latency, token usage, and cost, then has a judge score the answers on five criteria and compare them pairwise. It also studies the reliability of the judge (human agreement and bias analysis) and presents the results in a Streamlit dashboard.

## Pipeline overview

```
Dataset (#4)
   |
   v
Model Runner (#7)
   - unified LLM client (#5)
   - three candidate models (#6)
   |
   v
Judge (#8-#12)
   - scoring rubric (#8) -> JSON validation (#9) -> automatic evaluation (#10)
   - pairwise comparison (#11) -> win/loss/tie ranking (#12)
   |
   v
Reliability analysis (#20-#25)
   - blind human rating (#20) -> human/judge agreement (#22)
   - position bias (#23), verbosity bias (#24), consistency (#25)
   |
   v
Streamlit dashboard (#21, #26)
```

## Repository structure

Target layout:

- `data/` — benchmark questions and reference answers (Hiba, #4).
- `src/models/` — unified LLM client and the three candidate model adapters (Hiba, #5–#6).
- `src/benchmark/` — benchmark runner with latency, token usage, cost, and error/timeout handling (Hiba, #7).
- `src/judge/` — scoring rubric, JSON validation, automatic evaluator, pairwise comparison, and ranking (Salwa, #8–#12).
- `src/reliability/` — blind human rating, human/judge agreement, position bias, verbosity bias, and consistency checks (Chaimaa, #20, #22–#25).
- `dashboard/` — Streamlit dashboard (Chaimaa, #21, #26).
- `docs/reliability/` — documentation of each reliability analysis and the human/judge report for the 2026-12-17 run (Chaimaa).
- `scripts/` — manual helper scripts such as `try_judge.py` (Salwa).
- `tests/` — unit tests for models, runner, judge, and reliability (all members).
- `results/` — judge runs in `results/judge_runs/<run-id>/` (responses, evaluations, pairwise, rankings, reports) and human ratings in `results/human_ratings/`. Generated files are gitignored, except the committed human ratings.

## Team and responsibilities

- **Hiba** — Data & Model Runner: dataset (#4), unified LLM client (#5), candidate models (#6), benchmark runner (#7).
- **Salwa** — LLM Judge: rubric (#8), JSON validation (#9), automatic evaluator (#10), pairwise comparison (#11), ranking (#12).
- **Chaimaa** — Reliability & Dashboard: blind human rating (#20), human/judge agreement (#22), position bias (#23), verbosity bias (#24), consistency (#25), Streamlit dashboard (#21, #26).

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

Fill in the API keys in `.env`. Set `JUDGE_MODEL` to a LiteLLM model identifier for the judge (distinct from the three candidate models). Never commit `.env` or real keys.

## Judge reliability and dashboard

These steps read a judge run folder, `results/judge_runs/<run-id>/`. Without `--run-dir`, the latest run is used. None of them calls an API, except `scripts/run_consistency.py`.

### Blind human rating

```bash
python scripts/human_rating.py template --run-dir results/judge_runs/2026-12-17
# rate the CSV grid (no model names, no judge scores), then:
python scripts/human_rating.py validate results/human_ratings/ratings_*.csv
python scripts/human_rating.py unblind results/human_ratings/ratings_*.csv
```

The full procedure (shuffling, private key, validation, de-anonymisation) is in `docs/reliability/human_rating.md`.

### Reliability reports

```bash
python -m src.reliability.human_agreement --run-dir results/judge_runs/2026-12-17 \
    --human results/human_ratings/human_ratings_chaimaa.json
python -m src.reliability.position_bias   --run-dir results/judge_runs/2026-12-17
python -m src.reliability.verbosity_bias  --run-dir results/judge_runs/2026-12-17

# consistency: re-evaluates a small subset K times with the real judge (uses tokens)
python scripts/run_consistency.py --run-dir results/judge_runs/2026-12-17 --k 3 --limit 20
python -m src.reliability.consistency --run-dir results/judge_runs/2026-12-17
```

Each command writes a JSON report in `<run-dir>/reports/`. Details: `docs/reliability/`.

### Dashboard

```bash
streamlit run dashboard/app.py -- --run-dir results/judge_runs/2026-12-17
```

It reads local files only (no API key). A missing or incomplete report shows a warning with the command that regenerates it. See `dashboard/README.md` and the demo script in `docs/demo_dashboard.md`.

### Results on the 2026-12-17 run

24 answers (8 questions × 3 models), judge `groq/qwen/qwen3.8-27b` at temperature 0, one blind human rater. Full report: `docs/reliability/human_vs_judge_2026-12-17.md`.

| Measure | Result |
| --- | --- |
| Human/judge agreement, accuracy | weighted kappa 0.92 |
| Human/judge agreement, overall score | Spearman 0.55, MAE 0.45 |
| Leniency | judge mean 4.875 vs human 4.425 |
| Completeness / clarity | weak agreement (kappa 0.22 / 0.04) |
| Position bias | not detected: verdict flips in 2/24 pairs, position A wins 48% (p = 1.0) |
| Verbosity bias, pointwise | none: Spearman(length, score) = −0.15 (p = 0.50) |
| Verbosity bias, pairwise | longer answer wins 22/31 = 71% (p = 0.029) |
| Consistency | not measurable on this run (one evaluation per answer) |

The judge is reliable on factual accuracy but lenient, and prefers longer answers in pairwise comparisons. With one rater and 24 answers these are pipeline checks, not final estimates.

## Workflow rules

- `develop` is the integration branch: feature branch → PR → `develop`; `main` only receives stable releases from `develop`.
- One branch per issue: `feature/<issue#>-<short-name>`. Branches covering several issues or none (e.g. docs) use a descriptive name (feature/judge-core, docs/project-readme); link issues in the PR with "Closes #n".
- PRs are reviewed by another team member before merging.
- Conventional commits: `feat:`, `fix:`, `docs:`, `chore:`, `style:`, `test:`.
- No API keys committed; use `.env` locally and `.env.example` as the template.

## Roadmap

Detailed progress is tracked in the [GitHub issues](https://github.com/SalwaN23/LLM-as-a-Judge/issues) and the [GitHub Project board](https://github.com/SalwaN23/LLM-as-a-Judge/projects).

### Semaine 1 - Setup & Model Runner

- Goal: repository setup, benchmark dataset, unified LLM client, three candidate models, benchmark runner, and judge scoring foundation.
- Issues: #4–#10.
- Status: In progress.

### Semaine 2 - Judge Engine & Dashboard

- Goal: pairwise comparison, win/loss/tie ranking, and initial Streamlit dashboard.
- Issues: #11–#12; dashboard issue to be created.
- Status: In progress.

### Semaine 3 - Judge Reliability

- Goal: human scoring, human/judge agreement, position bias, verbosity bias, and consistency checks.
- Issues: #20–#26.
- Status: Done.

### Semaine 4 - Analysis & Final Delivery

- Goal: final analysis, visualizations, tests, documentation, report, and defense preparation.
- Issues: to be created.
- Status: Planned.

## Judge module documentation

See `src/judge/README.md` for the judge module.

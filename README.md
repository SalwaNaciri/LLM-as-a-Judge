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
Reliability analysis (planned, Chaimaa)
   - human/judge agreement, position bias, verbosity bias, consistency
   |
   v
Streamlit dashboard (planned, Chaimaa)
```

## Repository structure

Target layout:

- `data/` — benchmark questions and reference answers (Hiba, #4).
- `src/models/` — unified LLM client and the three candidate model adapters (Hiba, #5–#6).
- `src/benchmark/` — benchmark runner with latency, token usage, cost, and error/timeout handling (Hiba, #7).
- `src/judge/` — scoring rubric, JSON validation, automatic evaluator, pairwise comparison, and ranking (Salwa, #8–#12).
- `src/reliability/` — human/judge agreement, position bias, verbosity bias, and consistency checks (Chaimaa, issues to be created).
- `dashboard/` — Streamlit dashboard (Chaimaa, issue to be created).
- `notebooks/` — exploratory and reliability analysis notebooks (Chaimaa, issues to be created).
- `scripts/` — manual helper scripts such as `try_judge.py` (Salwa).
- `tests/` — unit tests for models, runner, judge, and reliability (all members).
- `results/` — runner responses (Hiba), judge evaluations (Salwa), and analysis reports (Chaimaa).

## Team and responsibilities

- **Hiba** — Data & Model Runner: dataset (#4), unified LLM client (#5), candidate models (#6), benchmark runner (#7).
- **Salwa** — LLM Judge: rubric (#8), JSON validation (#9), automatic evaluator (#10), pairwise comparison (#11), ranking (#12).
- **Chaimaa** — Reliability & Dashboard: human scoring, human/judge agreement, position and verbosity bias, consistency checks, Streamlit dashboard (issues to be created).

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
- Issues: to be created.
- Status: Planned.

### Semaine 4 - Analysis & Final Delivery

- Goal: final analysis, visualizations, tests, documentation, report, and defense preparation.
- Issues: to be created.
- Status: Planned.

## Runner documentation

See `docs/runner.md` for benchmark commands, sampling, resume behavior, budgets,
and free-tier warnings.

## Judge module documentation

See `src/judge/README.md` for the judge module.

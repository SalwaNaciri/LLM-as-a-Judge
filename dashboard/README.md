# Dashboard

Streamlit dashboard for the LLM-as-a-Judge benchmark. The result sections read **only** local files: they need no API key and make no network call. The **Test en direct** section is the exception: it calls the candidate models and the judge with the API keys from `.env`, and saves nothing.

## Run

From the repository root, with the virtual environment activated:

```bash
streamlit run dashboard/app.py                                          # latest run
streamlit run dashboard/app.py -- --run-dir results/judge_runs/2026-12-17
```

## Test en direct

Write a new question (and ideally a reference answer), choose the models and submit. The page shows each answer, the judge's scores, the pairwise verdicts and the winner: a win is 1 point and a tie 0.5, `overall_score` breaks equal points (and is the only criterion when pairwise is off). No winner is declared with fewer than two judged answers or when a pairwise comparison failed. An empty Z.AI answer is retried once with a larger token budget.

## Which run

The dashboard reads **one judge run**, a folder `results/judge_runs/<run-id>/` produced by `scripts/run_judge_real.py`:

1. `--run-dir` (after `--`), otherwise
2. the `DASHBOARD_RUN_DIR` environment variable, otherwise
3. the latest run under `results/judge_runs/` (by `generated_at` in its `manifest.json`).

The sidebar ("Data") lists every run and lets you switch. `DASHBOARD_RUNS_ROOT` changes the folder that holds the runs.

- **Required** folders: `responses/` and `evaluations/`. If the run or one of them is missing or empty, the app shows a clear error instead of empty pages.
- **Optional** folders: `pairwise/`, `rankings/` and `reports/`. A missing one is normal (step not run yet); the sidebar lists it and the matching section explains what it expects.

## Data read

| Section | Files (inside `<run-dir>/`) |
| --- | --- |
| Overview, model comparison | `responses/*.json` (runner), `evaluations/*.json` (judge) |
| Details | `evaluations/*.json` + responses |
| Judge reliability | `reports/{human_agreement,position_bias,verbosity_bias,consistency}.json` (written by `src/reliability`) |
| Ranking | `rankings/ranking_*.json` (`save_ranking`), otherwise computed from `pairwise/*.json` |

Reliability reports are generated offline before launching the dashboard:

```bash
python -m src.reliability.human_agreement --run-dir results/judge_runs/2026-12-17 \
    --human results/human_ratings/human_ratings_chaimaa.json
python -m src.reliability.position_bias --run-dir results/judge_runs/2026-12-17
python -m src.reliability.verbosity_bias --run-dir results/judge_runs/2026-12-17
```

`human_agreement` needs `--human results/human_ratings/human_ratings_chaimaa.json` for the committed pilot ratings; its default path `results/human_ratings/human_ratings.json` does not exist. `consistency` additionally requires repeated evaluations from `scripts/run_consistency.py` (API calls). If a report is missing, the dashboard shows guidance; if an existing report is incomplete or malformed, it shows a warning naming the report instead of crashing.

Question metadata (category, type, language) comes from `data/benchmark/benchmark.json` and feeds the shared filters.

- Synthetic example files (`sample_*.json`) are excluded by default. A sidebar checkbox includes them.
- Unreadable files are skipped and listed as warnings in the sidebar.
- Data is loaded **once** by a single cached loader (`st.cache_data`) and shared by every section. The "Reload files" button clears that cache.

## Code

- `dashboard/data.py`: defensive loaders returning DataFrames, plus the shared filters.
- `dashboard/views.py`: the five sections (overview, model comparison, details, reliability, ranking).
- `dashboard/app.py`: page configuration, sidebar navigation and filters.

Tests: `tests/test_dashboard_data.py` (loaders on the run fixture in `tests/fixtures/dashboard_results/`, missing run, missing required and optional folders) and `tests/test_dashboard_app.py` (Streamlit `AppTest`: no run, incomplete run, latest run by default, required data only, full fixture).

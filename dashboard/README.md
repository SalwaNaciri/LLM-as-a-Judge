# Dashboard

Streamlit dashboard for the LLM-as-a-Judge benchmark. It reads **only** local result files: it needs no API key and makes no network call.

## Run

From the repository root, with the virtual environment activated:

```bash
streamlit run dashboard/app.py
```

The app starts even when no result file exists: each section then explains which files it expects.

## Data read

| Section | Files |
| --- | --- |
| Overview, model comparison | `results/responses/*.json` (runner), `results/evaluations/*.json` (judge) |
| Details | `results/evaluations/*.json` + responses |
| Judge reliability | `results/reports/{human_agreement,position_bias,verbosity_bias,consistency}.json` |
| Ranking | `results/rankings/ranking_*.json` (`save_ranking`), otherwise computed from `results/pairwise/*.json` |

Question metadata (category, type, language) comes from `data/benchmark/benchmark.json` and feeds the shared filters.

- The results folder is set in the sidebar ("Data" section) or with the `DASHBOARD_RESULTS_ROOT` environment variable.
- Synthetic example files (`sample_*.json`) are excluded by default. A sidebar checkbox includes them.
- Unreadable files are skipped and listed as warnings in the sidebar.
- Data is loaded **once** by a single cached loader (`st.cache_data`) and shared by every section. The "Reload files" button clears that cache.

## Code

- `dashboard/data.py`: defensive loaders returning DataFrames, plus the shared filters.
- `dashboard/views.py`: the five sections (overview, model comparison, details, reliability, ranking).
- `dashboard/app.py`: page configuration, sidebar navigation and filters.

Tests: `tests/test_dashboard_data.py` (loaders on the fixtures in `tests/fixtures/dashboard_results/`) and `tests/test_dashboard_app.py` (Streamlit `AppTest` smoke tests, with and without results).

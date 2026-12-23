# Judge consistency

Question: does the judge give **the same score** when it evaluates the same answer again? Code: `src/reliability/consistency.py`.

## 1. Repeated evaluations (costs tokens)

```bash
python scripts/run_consistency.py --run-dir results/judge_runs/2026-12-17 --k 3 --limit 20
```

Without `--run-dir`, the latest run under `results/judge_runs/` is used, and its responses are read from `<run-dir>/responses/` (or `--responses FILE`).

- The script calls the existing evaluator (`evaluate_file`) K times with **the same parameters** (`JudgeConfig`: model, temperature 0.0 by default, max_tokens, judge version).
- Every repeat is saved in `<run-dir>/consistency/<run_id>_rep<i>.json`. Each record carries `run_id`, `repeat` and `k`. The subset used and the parameters are stored in `<run_id>_meta.json`.
- Use a small subset (`--limit` or `--question-ids`): K × N judge calls.

## 2. Analysis (offline, reproducible)

```bash
python -m src.reliability.consistency --run-dir results/judge_runs/2026-12-17 [--run-id <run_id>]
```

**One campaign at a time.** The analysis groups repeats by `run_id`: mixing two campaigns would merge their repeats (6 instead of 3) and give a wrong ICC. Without `--run-id`, the latest campaign is analysed and the others are listed in `summary.ignored_run_ids`. A duplicated (answer, repeat) pair is rejected.

**A normal judge run is not enough.** `evaluations/` holds one evaluation per answer, with no `repeat` field, so consistency cannot be measured from it. When `<run-dir>/consistency/` has no repeats, the command stops with a clear error (exit code 1) telling you to run `scripts/run_consistency.py` first.

It reads the saved repeats (successful records only) and computes:

| Metric | Level |
| --- | --- |
| Mean, standard deviation, range, exact match (all repeats identical) | per answer (`question_id`, `model`), for each criterion and `overall_score` |
| Mean standard deviation, exact-match rate | global, per model and per criterion |
| ICC(1,1), one-way random effects | `overall_score`, computed with numpy on answers that have at least K repeats |
| Unstable answers | a criterion varies by ≥ 2 points, or `overall_score` varies by ≥ 0.4 |

`summary.fixed_params` checks that every repeat used the same judge parameters.

Output: `<run-dir>/reports/consistency.json`. Tests: `tests/test_consistency.py` use a fake judge client (no network).

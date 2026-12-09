# Judge consistency

Question: does the judge give **the same score** when it evaluates the same answer again? Code: `src/reliability/consistency.py`.

## 1. Repeated evaluations (costs tokens)

```bash
python scripts/run_consistency.py --responses results/responses/<runner file>.json --k 3 --limit 20
```

- The script calls the existing evaluator (`evaluate_file`) K times with **the same parameters** (`JudgeConfig`: model, temperature 0.0 by default, max_tokens, judge version).
- Every repeat is saved in `results/consistency/<run_id>_rep<i>.json`. Each record carries `run_id`, `repeat` and `k`. The subset used and the parameters are stored in `<run_id>_meta.json`.
- Use a small subset (`--limit` or `--question-ids`): K × N judge calls.

## 2. Analysis (offline, reproducible)

```bash
python -m src.reliability.consistency
```

It reads the saved repeats (successful records only) and computes:

| Metric | Level |
| --- | --- |
| Mean, standard deviation, range, exact match (all repeats identical) | per answer (`question_id`, `model`), for each criterion and `overall_score` |
| Mean standard deviation, exact-match rate | global, per model and per criterion |
| ICC(1,1), one-way random effects | `overall_score`, computed with numpy on answers that have at least K repeats |
| Unstable answers | a criterion varies by ≥ 2 points, or `overall_score` varies by ≥ 0.4 |

`summary.fixed_params` checks that every repeat used the same judge parameters.

Output: `results/reports/consistency.json`. Tests: `tests/test_consistency.py` use a fake judge client (no network).

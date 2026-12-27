# Position bias

Question: does the pairwise judge prefer an answer because of **where it is shown** (A or B) rather than what it says? Code: `src/reliability/position_bias.py`.

## Input

Every `*.json` file in `<run-dir>/pairwise/`, where `<run-dir>` is a judge run folder such as `results/judge_runs/2026-12-17/` (see `src/reliability/run_dir.py`). By default each pair is judged twice: in the normal order and in the reversed order (`reversed=true`). The `agrees` flag says whether both orders picked the same winner.

## Metrics

| Metric | Without bias | Computation |
| --- | --- | --- |
| **Flip rate** | close to 0 | share of (question, model pair) judged in both orders whose verdict changes (`agrees == false`) |
| **Position-A win rate** | close to 50% | among non-tie verdicts, share won by the answer shown in A; exact two-sided binomial test against 0.5 |
| Tie rate | — | share of `tie` verdicts (reported, excluded from the A rate) |
| Per model: win rate in A vs in B | gap close to 0 | `delta_a_minus_b` |

Every rate comes with its count `n` and a 95% Wilson confidence interval. Failed comparisons (`status != "success"`) are excluded and counted in `summary.failed_excluded`. When `agrees` is missing, it is recomputed from the two winners.

Breakdowns: `by_model_pair`, `by_question_type` and `by_model`.

**Caveat (independence).** The binomial test and the Wilson intervals treat every verdict as independent. The normal and reversed runs of the same pair are not independent (same question, same two answers), so the p-value is optimistic. Read it as an indication, not a strict test. With a small run (8 questions, 24 pairs in `2026-12-17`), the intervals are wide and the report mainly validates the pipeline.

## Run

```bash
python -m src.reliability.position_bias                                   # latest run
python -m src.reliability.position_bias --run-dir results/judge_runs/2026-12-17
```

Without `--run-dir`, the latest run under `results/judge_runs/` is used (by `generated_at` in its manifest). A missing run or missing `pairwise/` folder stops with a clear error and exit code 1; no empty report is written.

Output: `<run-dir>/reports/position_bias.json`, which the dashboard reliability page reads. Tests: `tests/test_position_bias.py` (no bias, full bias, ties, failures, missing `agrees` flag).

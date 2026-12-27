# Human/judge agreement

Question: does the LLM judge score answers the way humans do? Code: `src/reliability/human_agreement.py`.

## Inputs

- Human ratings: `results/human_ratings/human_ratings.json` by default, produced by `scripts/human_rating.py unblind` (see [human_rating.md](human_rating.md)). The committed ratings for the `2026-12-17` pilot are in `results/human_ratings/human_ratings_chaimaa.json` (rater `chaimaa`), so pass that file explicitly with `--human`.
- Judge evaluations: every `*.json` file in `<run-dir>/evaluations/`, where `<run-dir>` is a judge run folder such as `results/judge_runs/2026-12-17/` (see `src/reliability/run_dir.py`). Only records with `status == "success"` and five numeric scores are used.

The two sources are joined on `(question_id, model)` (inner join). When several raters scored the same answer, the human reference is the **mean** of their scores. If the judge evaluated an answer several times, its scores are averaged too.

## Metrics (per criterion and for `overall_score`)

| Metric | Meaning | Implementation |
| --- | --- | --- |
| Spearman ρ | Does the judge rank answers in the same order as humans? | `scipy.stats.spearmanr` |
| Quadratic weighted κ | Agreement on the 1–5 scale, with large gaps penalised more | `sklearn.metrics.cohen_kappa_score(weights="quadratic", labels=1..5)` |
| MAE | Mean absolute gap, in points out of 5 | computed directly |

`overall_score` is **recomputed** on both sides as the mean of the five criteria (the judge's own rule), after averaging raters. The judge's stored `overall_score` is checked against this recomputation; any gap above 0.01 is listed in `summary.judge_overall_mismatches` (expected: empty).

κ needs integer categories, so human means and `overall_score` are rounded half up before computing it. Every metric is reported with `n`, the number of paired items it was computed on.

## Degenerate cases (documented nulls, never exceptions)

| Flag | Cause | Effect |
| --- | --- | --- |
| `no_pairs` | No paired item | all metrics `null` |
| `insufficient_data` | fewer than 2 pairs | only MAE is computed |
| `constant_human` / `constant_judge` | a column has a single value | Spearman `null`; κ is computed when it is defined (exactly 1.0 when both sides are identical) |

## Run

```bash
# committed pilot ratings: --human points to the chaimaa file
python -m src.reliability.human_agreement \
    --run-dir results/judge_runs/2026-12-17 \
    --human results/human_ratings/human_ratings_chaimaa.json

# latest run, same committed ratings
python -m src.reliability.human_agreement \
    --human results/human_ratings/human_ratings_chaimaa.json
```

Without `--run-dir`, the latest run under `results/judge_runs/` is used. The default for `--human` is `results/human_ratings/human_ratings.json`; because the committed pilot file is named `human_ratings_chaimaa.json`, `--human results/human_ratings/human_ratings_chaimaa.json` is required (omitting it fails with a missing human ratings file). A missing run, missing `evaluations/` folder or missing human ratings file stops with a clear error and exit code 1.

Outputs:

- `<run-dir>/reports/human_agreement.json`: `summary` (item counts, unpaired items, raters), `global` and `per_model` metrics, and the paired items used.
- `<run-dir>/reports/human_agreement.csv`: one row per (scope, model, target).

The dashboard reads the JSON file. Tests: `tests/test_human_agreement.py` (perfect, moderate, null and reversed agreement, degenerate inputs, offline end-to-end run).

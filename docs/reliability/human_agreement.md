# Human/judge agreement

Question: does the LLM judge score answers the way humans do? Code: `src/reliability/human_agreement.py`.

## Inputs

- Human ratings: `results/human_ratings/human_ratings.json`, produced by `scripts/human_rating.py unblind` (see [human_rating.md](human_rating.md)).
- Judge evaluations: every `*.json` file in `results/evaluations/` (output of `evaluate_file`). Only records with `status == "success"` and five numeric scores are used.

The two sources are joined on `(question_id, model)` (inner join). When several raters scored the same answer, the human reference is the **mean** of their scores. If the judge evaluated an answer several times, its scores are averaged too.

## Metrics (per criterion and for `overall_score`)

| Metric | Meaning | Implementation |
| --- | --- | --- |
| Spearman ρ | Does the judge rank answers in the same order as humans? | `scipy.stats.spearmanr` |
| Quadratic weighted κ | Agreement on the 1–5 scale, with large gaps penalised more | `sklearn.metrics.cohen_kappa_score(weights="quadratic", labels=1..5)` |
| MAE | Mean absolute gap, in points out of 5 | computed directly |

κ needs integer categories, so human means and `overall_score` are rounded half up before computing it. Every metric is reported with `n`, the number of paired items it was computed on.

## Degenerate cases (documented nulls, never exceptions)

| Flag | Cause | Effect |
| --- | --- | --- |
| `no_pairs` | No paired item | all metrics `null` |
| `insufficient_data` | fewer than 2 pairs | only MAE is computed |
| `constant_human` / `constant_judge` | a column has a single value | Spearman `null`; κ is computed when it is defined (exactly 1.0 when both sides are identical) |

## Run

```bash
python -m src.reliability.human_agreement
```

Outputs:

- `results/reports/human_agreement.json`: `summary` (item counts, unpaired items, raters), `global` and `per_model` metrics, and the paired items used.
- `results/reports/human_agreement.csv`: one row per (scope, model, target).

The dashboard reads the JSON file. Tests: `tests/test_human_agreement.py` (perfect, moderate, null and reversed agreement, degenerate inputs, offline end-to-end run).

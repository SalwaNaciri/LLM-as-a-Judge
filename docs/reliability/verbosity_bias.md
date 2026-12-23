# Verbosity bias

Question: does the judge give **longer** answers better scores? Code: `src/reliability/verbosity_bias.py`.

## Inputs

All inputs come from one judge run folder `<run-dir>` (for example `results/judge_runs/2026-12-17/`, see `src/reliability/run_dir.py`).

- Runner responses: `<run-dir>/responses/*.json` (required). Answer length = `output_tokens` when present, otherwise the word count of `response`. The report shows which source was used (`summary.length_sources`).
- Judge evaluations: `<run-dir>/evaluations/*.json` (required, `status == "success"`), joined to the lengths on `(question_id, model)`.
- Pairwise results (optional): `<run-dir>/pairwise/*.json`. When the folder is missing, the `pairwise` section is empty and the report lists a warning in `warnings`.

## Analyses

| Analysis | Meaning |
| --- | --- |
| `global` | Spearman ρ between length and score (`overall_score` and each criterion) over all answers |
| `within_question` | Same correlation after centring length and score **per question**. This removes the "hard question → long answers and low scores" effect and is the main indicator. |
| `effect_size` | Mean `overall_score` gap between the longest and the shortest answer of each question, plus the paired Cohen's d |
| `per_model` | Mean and median length, mean score, and the length/score correlation for each model |
| `pairwise` | Share of non-tie verdicts won by the **longer** answer (50% without bias), with a 95% Wilson CI and a binomial test. Ties, equal lengths and missing lengths are excluded and counted. |

Degenerate inputs (fewer than 3 points, constant length or constant score) return `rho = null` with a flag (`insufficient_data`, `constant_length`, `constant_score`).

**Caveats.**
- *Independence*: the pairwise binomial test counts the normal and reversed runs of the same pair as two independent verdicts. They are not (same question, same answers), so its p-value is optimistic.
- *Power*: with a small run (8 questions and 24 answers in `2026-12-17`), every correlation and test has very low power. A non-significant result does not show the absence of bias; the report mainly validates the pipeline.

## Run

```bash
python -m src.reliability.verbosity_bias                                   # latest run
python -m src.reliability.verbosity_bias --run-dir results/judge_runs/2026-12-17
```

Without `--run-dir`, the latest run under `results/judge_runs/` is used. A missing run, `responses/` or `evaluations/` folder stops with a clear error and exit code 1; no empty report is written.

Output: `<run-dir>/reports/verbosity_bias.json`. Tests: `tests/test_verbosity_bias.py`.

# Verbosity bias

Question: does the judge give **longer** answers better scores? Code: `src/reliability/verbosity_bias.py`.

## Inputs

- Runner responses: `results/responses/*.json`. Answer length = `output_tokens` when present, otherwise the word count of `response`. The report shows which source was used (`summary.length_sources`).
- Judge evaluations: `results/evaluations/*.json` (`status == "success"`), joined to the lengths on `(question_id, model)`.
- Pairwise results (optional): `results/pairwise/*.json`.

## Analyses

| Analysis | Meaning |
| --- | --- |
| `global` | Spearman ρ between length and score (`overall_score` and each criterion) over all answers |
| `within_question` | Same correlation after centring length and score **per question**. This removes the "hard question → long answers and low scores" effect and is the main indicator. |
| `effect_size` | Mean `overall_score` gap between the longest and the shortest answer of each question, plus the paired Cohen's d |
| `per_model` | Mean and median length, mean score, and the length/score correlation for each model |
| `pairwise` | Share of non-tie verdicts won by the **longer** answer (50% without bias), with a 95% Wilson CI and a binomial test. Ties, equal lengths and missing lengths are excluded and counted. |

Degenerate inputs (fewer than 3 points, constant length or constant score) return `rho = null` with a flag (`insufficient_data`, `constant_length`, `constant_score`).

## Run

```bash
python -m src.reliability.verbosity_bias
```

Output: `results/reports/verbosity_bias.json`. Tests: `tests/test_verbosity_bias.py`.

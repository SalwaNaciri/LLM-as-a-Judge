# Human rating (blind human reference)

The human ratings are the reference used to measure how far the LLM judge can be trusted (human/judge agreement, issue #22). Humans rate a 30-question sample on **the same five criteria as the judge** (`accuracy`, `relevance`, `completeness`, `clarity`, `instruction_following`, integers from 1 to 5), **without knowing which model wrote the answer**.

Code: `src/reliability/human_rating.py`. Command-line tool: `scripts/human_rating.py`.

## 1. Sample (reproducible)

```bash
python scripts/human_rating.py sample            # seed 42, 30 questions
```

- Source: `data/benchmark/benchmark.json` (220 questions, 12 categories, 200 `multiple_choice` + 20 `open_ended`).
- Method: stratified by category. Every category gets one question; the remaining 18 are shared in proportion to category size (largest-remainder method). If a question type is missing from the result, a question of that type replaces one from the largest category.
- Output: `results/human_ratings/sample_manifest.json` (seed, source, `question_ids`, breakdown by category, type and language). This manifest is committed: the same seed always gives the same 30 questions.

## 2. Blind rating grid

**From a judge run (recommended).** Rate every answer the judge scored in one run, so the human/judge agreement is computed on the same answers:

```bash
python scripts/human_rating.py template --run-dir results/judge_runs/2026-12-17
```

- Reads the answers in `<run-dir>/responses/*.json` (24 answers for `2026-12-17`: 8 questions × 3 models) and keeps only those the judge scored successfully, so every rated answer has a judge score to compare with. From `evaluations/` it reads only the `(question_id, model)` keys and the `status`, never a score or a justification; answers the judge failed on are dropped and counted in the output. It never opens `pairwise/` or `rankings/`. If `evaluations/` is missing, every successful answer is kept and a warning is printed.
- Note: the `2026-12-17` run only shares `q023` with the 30-question sample above, which is why the run mode exists.

**From the 30-question sample**, once the model runner (#7) has produced responses for it:

```bash
python scripts/human_rating.py template --responses results/responses/<runner file>.json
```

In both modes:

- One row per (question × model) whose response has `status == "success"`.
- Rows are shuffled with the manifest seed **plus a random private salt**, then renamed `R001`, `R002`, … The grid **contains no model name**. The seed is public (committed manifest), so a seed-only shuffle could be replayed to recover each row's model; the salt is drawn fresh at every `template` run and stored only in the key file, which git ignores.
- `results/human_ratings/rating_template.csv`: the grid given to raters (UTF-8 with BOM, opens directly in Excel).
- `results/human_ratings/blinding_key.json`: `{"seed", "salt", "ratings": {rating_id -> {question_id, model}}}`. **Raters must not open it.** Only the person who runs `unblind` uses it. Never commit or share it before every rater has finished. Running `template` again draws a new salt and a new order, so regenerate the grid only before rating starts.
- Sampled questions without any usable response are printed as a warning.

## 3. Procedure for the raters (2 or 3 independent people)

**Who may rate.** Only people who have not seen the judge's scores, pairwise verdicts or ranking for this run (for example in `evaluations/`, `pairwise/`, `rankings/`, the dashboard or a PDF/HTML report of the run). If a rater has seen any of them, record it in the report as a limitation.

**What raters must not open before they finish:**

- the run's response files (`<run-dir>/responses/*.json`, the runner output under `results/responses/`): each record names the model;
- `blinding_key.json`;
- `evaluations/`, `pairwise/`, `rankings/`, `reports/` and any exported report of the run.

Raters work only from the grid (`rating_template.csv`, or an Excel copy of it).

1. Each rater copies the grid to `results/human_ratings/ratings_<first name>.csv`.
2. For each row, read the question, the options (`choices`), the reference answer and then the answer. Fill the five criteria with **integers from 1 to 5**, put your first name in `scorer`, and optionally add a comment in `notes`.
3. Use the same rubric as the judge (`src/judge/prompts.py`). Do not try to guess the model, and do not talk about your scores with the other raters before everyone has finished.
4. Rate everything in the order of the grid (it is already shuffled). Do not skip rows.
5. Check your file:
   ```bash
   python scripts/human_rating.py validate results/human_ratings/ratings_*.csv
   ```
   The command lists every error (empty or header-only file, missing score, score not between 1 and 5, unknown or duplicated `rating_id`, empty `scorer`) and the coverage of each rater. A file saved by Excel with `;` separators is accepted.

## 4. Unblinding

```bash
python scripts/human_rating.py unblind results/human_ratings/ratings_*.csv
```

This step refuses to run while any error remains. It also refuses **partial coverage**: every rater must have rated every row of the grid, otherwise the number of raters would change from one answer to the next and bias the agreement. Pass `--allow-partial` only if you accept that on purpose (unrated rows are then absent for that rater). By default it writes `results/human_ratings/human_ratings.json` (use `--output` to choose another filename), with one record per (rater, answer):

| Field | Content |
| --- | --- |
| `question_id`, `model` | Same keys as the judge evaluations |
| `accuracy` … `instruction_following` | Integers from 1 to 5 |
| `overall_score` | Mean of the 5 criteria, rounded to 2 decimals (same rule as the judge) |
| `scorer` | Rater identity |
| `notes` | Free comment or `null` |
| `rating_id` | Blind identifier (traceability) |

This file is what the human/judge agreement analysis (#22) reads. The committed ratings for the `2026-12-17` pilot are stored as `results/human_ratings/human_ratings_chaimaa.json`; because `src.reliability.human_agreement` defaults to `human_ratings.json`, run it with `--human results/human_ratings/human_ratings_chaimaa.json` (see [human_agreement.md](human_agreement.md)).

## 5. Limitations

- **Small sample in run mode.** The `2026-12-17` run has 24 answers (8 questions × 3 models), and many of them get the top score. Spearman and quadratic weighted kappa computed on so few points have wide confidence intervals, and the answers are not independent (three models per question). With this run the agreement figures mainly validate the pipeline; they are not a strong measure of judge reliability, and the report must say so.
- **Larger human reference.** Rating the 30-question sample (90 answers) gives more power, but only once the judge has also scored those answers; otherwise there is nothing to compare with. This is the recommended next step if time allows.
- **Single rater.** With one rater there is no inter-rater agreement, so the human reference itself has unknown noise.

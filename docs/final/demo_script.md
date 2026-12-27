# Demo Script — LLM-as-a-Judge

**Format:** live walkthrough with slides, offline CLI checks, and the Streamlit dashboard  
**Target duration:** 10–12 minutes, plus Q&A  
**Mode:** offline, using the saved pilot run; no provider API calls and no API keys shown  
**Deck:** `docs/final/slides.pptx` (15 slides)  
**Report:** `docs/final/report.md` / `docs/final/report.docx`  
**Pilot run:** `results/judge_runs/2026-12-17/`

> The demo reads local files only. Do **not** open `.env`, print environment variables, or run `scripts/run_judge_real.py --real`, `scripts/test_candidate_apis.py`, `scripts/try_judge.py`, or `scripts/run_consistency.py` during the demo; those can make paid API calls.

## 1. Before the demo (T-15 minutes)

From the repository root, activate the virtual environment:

```bash
# Git Bash
source .venv/Scripts/activate

# PowerShell
.venv\Scripts\Activate.ps1
```

Confirm the local pilot artifacts exist:

```bash
ls results/judge_runs/2026-12-17/manifest.json
ls results/judge_runs/2026-12-17/responses/judge_subset.json
ls results/judge_runs/2026-12-17/evaluations/evaluations_judge_subset.json
ls results/judge_runs/2026-12-17/pairwise/pairwise_judge_subset.json
ls results/judge_runs/2026-12-17/rankings/ranking_judge_subset.json
ls results/judge_runs/2026-12-17/reports/human_agreement.json
ls results/judge_runs/2026-12-17/reports/position_bias.json
ls results/judge_runs/2026-12-17/reports/verbosity_bias.json
ls results/human_ratings/human_ratings_chaimaa.json
```

- [ ] Run the benchmark validation once and confirm the success message:

```bash
python scripts/validate_benchmark.py
```

- [ ] Rehearse the three offline reliability commands in Section 4; they regenerate the local report JSON files with the same values.
- [ ] Confirm `http://localhost:8501` is free or know which port Streamlit selects.
- [ ] Close notifications; set terminal font to at least 16 pt; open the browser at 100% zoom and hide bookmarks if they distract.
- [ ] Keep `docs/final/report.md` or `docs/final/report.docx` open as the fallback if the dashboard is slow.
- [ ] Do not pre-open `results/test_run_3q.json` during the talk; it is only needed to replay the real judge command, not the reliability analyses or dashboard. Most generated files under `results/` are gitignored and must be present locally.

## 2. Run of show

| Time | Segment | Slides | Action / message |
| --- | --- | --- | --- |
| 0:00–1:00 | Opening and problem | 1–2 | Team, project goal, four research questions. |
| 1:00–2:15 | Architecture and dataset | 3–4 | Five-layer pipeline; run `validate_benchmark.py`; 220 questions, 110/110 EN/FR. |
| 2:15–3:45 | Models and judge design | 5–6 | Three candidates + one distinct judge; five criteria; strict JSON and injection defenses; pairwise both orders. |
| 3:45–4:45 | Pilot protocol | 7 | 8 questions × 3 models = 24 answers; 72 planned calls; blind human rating; single-rater caveat. |
| 4:45–6:15 | Quality and trade-offs | 8–9 | Judge: groq first; pairwise groq > zai > cohere; latency gap; cost incomplete. |
| 6:15–7:45 | Reliability and biases | 10–11 | Accuracy agreement strong, overall moderate; +0.45 leniency; no clear position bias; pairwise length signal. |
| 7:45–8:30 | Synthesis | 12 | RQ1–RQ4 answers with the pilot caveat. |
| 8:30–10:30 | Offline CLI and dashboard | 11 → dashboard → 15 | Run reliability commands, show Streamlit sections. |
| 10:30–11:30 | LoRA fine-tuning, limits, conclusion | 13–15 | Final LoRA result on 448 validation examples; next steps; close. |
| 11:30–12:00 | Questions | 15 | Use backup answers below. |

## 3. Detailed talk track

### 0:00–1:00 — Opening and problem (slides 1–2)

- Introduce the team and the project: comparing several LLMs manually is slow and subjective.
- State the setup: three candidate models plus one separate judge, scored with five criteria and pairwise comparisons, then tested for reliability and bias.
- Point to the four RQs: best quality, best quality/latency/cost trade-off, judge reliability, and biases.

### 1:00–2:15 — Architecture and dataset (slides 3–4)

- Walk left to right across the five layers: benchmark → model runner → LLM judge → reliability → dashboard.
- Highlight the data contracts: JSON/CSV files, resumable chunks, no database required; prompts are French, JSON keys English, justifications follow the question language.
- Run:

```bash
python scripts/validate_benchmark.py
```

Expected result: `BENCHMARK VALIDATION SUCCESSFUL`, with 220 questions, 110 English / 110 French, 200 EU-MMLU and 20 custom questions.

- Point out the 12 categories and the custom Big Data/reasoning/coding/general-knowledge items.
- Clarify that the 30-question human sample is defined separately; the pilot human rating covered the 24 judged answers instead.

### 2:15–3:45 — Models and judge design (slides 5–6)

- Read the four identifiers: three candidates (`groq/openai/gpt-oss-120b`, `zai/glm-4.5-flash`, `cohere/command-r7b-12-2024`) and one separate judge (`groq/qwen/qwen3.8-27b`).
- Note the pinned parameters: temperature 0.0, max_tokens 1024, and judge retries 0 in the pilot manifest.
- Explain the five criteria scored 1–5; the overall score is computed in code as their mean.
- Emphasize the guardrails: JSON-only strict validation, HTML-escaped data in explicit tags, prompt-injection rule, reference answer anchor, pairwise in both orders, and fused ranking to avoid double counting.

### 3:45–4:45 — Pilot protocol (slide 7)

- State the sample: 8 of 20 eligible questions selected with seed 42; 24 answers (6 open-ended + 2 multiple-choice; 4 EN + 4 FR).
- 72 planned calls = 24 scoring + 48 pairwise (8 × 3 pairs × 2 orders); all 24 evaluations and 48 pairwise records succeeded.
- Explain the blind human workflow: no model name, no judge scores or justifications, shuffled IDs with a private salt, same five criteria.
- Be explicit about the limitation: one rater (`chaimaa`), so inter-rater agreement cannot be measured.

### 4:45–6:15 — Quality and trade-offs (slides 8–9)

- Judge mean overall scores: groq 4.975, cohere 4.825, zai 4.825; accuracy separates most (groq 5.000, zai 4.500, cohere 4.375).
- Ceiling effect: relevance and instruction following are 5/5 for every answer.
- Pairwise ranking: groq > zai > cohere; two inconsistent groq–zai comparisons are counted as ties.
- Latency: groq 1.37 s, cohere 4.23 s, zai 65.90 s mean; groq is about 48× faster than zai.
- Cost: only cohere has recorded cost (mean $0.000070); groq is `null` and zai is `0.0`. No dated pricing table is recorded, so RQ2 cannot close on cost.
- Note that latency was measured once per answer; percentiles need repeated measurements.

### 6:15–7:45 — Reliability and biases (slides 10–11)

- Human/judge agreement uses 24 answers, 8 questions, 1 rater:
  - Accuracy: Spearman ρ = 0.72, quadratic weighted κ = 0.92, MAE = 0.21.
  - Overall: Spearman ρ = 0.55, quadratic weighted κ = 0.23, MAE = 0.45.
- Judge leniency: overall mean 4.875 vs human 4.425 (+0.45); judge is higher on every criterion.
- Accuracy agreement is driven by the two wrong q023 answers (cohere C and zai A; correct option B), both scored accuracy 1 by the judge.
- Position bias: 2/24 verdict flips (8.3%), position-A win rate 15/31 = 48.4%, p = 1.0; intervals are wide and both flips are in groq–zai.
- Verbosity: individual correlation is not positive (ρ = −0.145, p = 0.499); within-question ρ = 0.014. In pairwise comparisons, the longer answer wins 22/31 non-tie verdicts = 71.0% (p = 0.029; CI [53.4%, 83.9%]).
- Consistency is not measured: no repeated evaluations exist. The implementation is ready but needs `scripts/run_consistency.py`, which makes API calls.
- Close with the caveat: these are pilot signals that validate the pipeline, not stable bias estimates.

### 7:45–8:30 — Synthesis (slide 12)

- RQ1: judge favors groq; human favors zai with small gaps; too small to settle the question.
- RQ2: groq leads on speed and judge score; cost is unresolved; no final trade-off.
- RQ3: accuracy agreement strong, overall moderate, judge lenient; consistency missing.
- RQ4: no clear position bias; pairwise length effect is the main bias signal; ceiling effects limit discrimination.

## 4. Live offline CLI and dashboard

### 4.1 Regenerate the reliability reports

```bash
python -m src.reliability.human_agreement \
    --run-dir results/judge_runs/2026-12-17 \
    --human results/human_ratings/human_ratings_chaimaa.json

python -m src.reliability.position_bias --run-dir results/judge_runs/2026-12-17
python -m src.reliability.verbosity_bias --run-dir results/judge_runs/2026-12-17
```

- The explicit `--human results/human_ratings/human_ratings_chaimaa.json` is required; the CLI default `results/human_ratings/human_ratings.json` does not exist.
- Point to the reported numbers as they appear: accuracy ρ 0.72 / κ 0.92 / MAE 0.21; overall ρ 0.55 / κ 0.23 / MAE 0.45; position flip 8.3% and position-A 48.4%; pairwise longer-answer share 71.0%.

Optional honest negative check:

```bash
python -m src.reliability.consistency --run-dir results/judge_runs/2026-12-17
```

This stops with an explanation (exit code 1) asking for repeated evaluations from `scripts/run_consistency.py`. Frame it as a known gap (not measured in this pilot), then move on; do not run the API consistency script.

### 4.2 Launch the dashboard

```bash
streamlit run dashboard/app.py -- --run-dir results/judge_runs/2026-12-17
```

Open the URL printed by Streamlit (usually `http://localhost:8501`). The UI is in French; the sidebar sections and demo points are:

1. **Vue d'ensemble (Overview):** 220 benchmark questions, 24 answers, 24 successful evaluations; confirm the selected run is `2026-12-17`.
2. **Comparaison des modèles (Model comparison):** judge scores, latency and cost panels. Note the missing cost for groq and zero for zai; use the trade-off view to show why RQ2 is not final.
3. **Détails (Details):** filter or search q023 to show the two incorrect answers (cohere C, zai A; correct option B); optionally inspect q018/cohere for the judge/human gap.
4. **Fiabilité du juge (Judge reliability):** tabs *Accord humain/juge*, *Biais de position*, *Biais de verbosité*, *Cohérence*.
   - Agreement tab → ρ/κ/MAE and leniency values from slide 10.
   - Position and verbosity tabs → slide 11 values.
   - Consistency tab → missing-report guidance, not a crash; explain that repeated evaluations are the next step.
5. **Classement (Ranking):** groq > zai > cohere with 8/1/7, 6/2/8, and 0/11/5 records; mention the two inconsistent fused comparisons.

Stop the server with `Ctrl+C` when finished.

## 5. Closing (slides 13–15)

- **Slide 13 — LoRA experiment:** separate Colab fine-tuning of `Qwen2.5-1.5B-Instruct` on `nvidia/HelpSteer2` preference data (8,677 train / 448 validation, English; LoRA r = 16; one pass). Baselines: 43.1% agreement and 42.4% always-“B”. There is no reference answer in this dataset. On the 448 validation examples, agreement rises to 53.8% after training (+10.7 points). Limits: single run, English only, 1.5B model, not integrated into the pipeline, not compared with the Qwen 3.8 judge. This experiment is separate from the pilot.
- **Slide 14 — Limitations and next steps:** pilot scale, single rater, leniency/ceiling, missing consistency, incomplete cost/latency, selection-evidence gaps, and LoRA experiment limits; then the six next steps.
- **Slide 15 — Conclusion:** the project delivers a working end-to-end pipeline, but the pilot validates methodology rather than final reliability. Invite questions.

## 6. Q&A backup

- **Why only 8 questions?** The saved run is a pilot that validates the pipeline; 8 of 20 eligible questions were selected with seed 42. The full benchmark has 220 questions.
- **Why does the judge look lenient?** Ceiling effects: relevance and instruction following are 5/5 on every answer; judge overall mean is 4.875 vs 4.425 human (+0.45).
- **How can accuracy agreement be strong while overall agreement is moderate?** Accuracy is driven by clear right/wrong cases (the two wrong q023 answers). Overall agreement is compressed by near-top scores and weak completeness/clarity agreement.
- **Why is the pairwise longer-answer preference real?** In this pilot it is statistically significant (22/31, p = 0.029), but the binomial test treats verdicts as independent and n is small; treat it as a hypothesis for the larger run.
- **Why no consistency number?** No repeated evaluations exist in the run; the CLI correctly stops and explains how to generate them. Repeats require extra API calls and are a next step.
- **Why can’t you pick a quality/cost winner?** `cost_usd` is present only for cohere, missing for groq, and zero for zai; there is no dated pricing table. Latency is also a single measurement per answer.
- **Why are the judge prompts French?** They were implemented in French in `src/judge/prompts.py`; JSON keys remain English and justifications are requested in the question language. This is documented for reproducibility.
- **What is still missing from the model-selection rationale?** The report records identifiers, parameters, and separation, but pre-selection quality, pricing, licensing, availability, and latency evidence are not in the repository and are marked as not documented.
- **What is the LoRA experiment for?** It tests whether a small fine-tuned pairwise judge can learn preference judgment without a reference answer; agreement rose from 43.1% to 53.8% on 448 validation examples (single run, English only).

## 7. Fallbacks

- **Dashboard fails to start:** keep the terminal error, then show the relevant sections of `docs/final/report.md` / `report.docx` and slides 8–11. The report contains the same tables and commands.
- **A report file is missing:** rerun the matching offline command in Section 4.1. If `human_agreement` complains about missing ratings, confirm the `--human` path points to `human_ratings_chaimaa.json`.
- **Local generated run files are missing:** the saved outputs are mostly gitignored; use the report tables and reliability note `docs/reliability/human_vs_judge_2026-12-17.md` as fallback, and restore the local pilot artifact folder before presenting the live dashboard.
- **No network / API key issue:** nothing in the demo calls an API; do not attempt live model or consistency runs.
- **Short on time (5-minute cut):** show slides 1, 3, 4, 8, 10, 11, 13, 15; run only `human_agreement` and the dashboard overview, reliability, and ranking sections.

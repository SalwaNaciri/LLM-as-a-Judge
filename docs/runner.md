# Benchmark Runner

The runner sends benchmark questions to the three candidate models, records
latency, token usage, cost, and status, and resumes safely after interruption.

## Commands

Preview a run without making API calls:

```bash
python -m src.benchmark.runner --dry-run --models groq --limit 3
```

Run a small real test:

```bash
python -m src.benchmark.runner --real --models groq,zai,cohere --limit 3
```

The same launcher is available as a script:

```bash
python scripts/run_benchmark.py --real --limit 3
```

Real calls are refused unless `--real` is present. Without `--yes`, the runner
prints the planned call count and asks you to type `run` before sending
requests. `--dry-run` never requires `--real`.

## Options

| Option | Purpose |
|---|---|
| `--benchmark PATH` | Benchmark JSON file (default: `data/benchmark/benchmark.json`). |
| `--output PATH` | Results file (default: `results/responses/benchmark_responses.json`). |
| `--models a,b,c` | Candidate providers to run. |
| `--limit N` | Use the first N questions. |
| `--sample N` | Use a deterministic stratified sample of N questions. |
| `--seed N` | Sampling seed (default: 42). |
| `--manifest PATH` | Sampling manifest path (default: `<output>.manifest.json`). |
| `--max-calls N` | Global API call budget for this run. |
| `--dry-run` | Print the plan without making calls. |
| `--real` | Allow real API calls. |
| `--yes` | Skip the typed confirmation. |

`--limit` and `--sample` are mutually exclusive. `--sample` balances questions
across language and question type by round-robin over shuffled strata. The
manifest records the seed, requested and selected counts, per-stratum counts,
and selected question IDs.

## Resume behavior

Successful `(question_id, model)` records are skipped. Existing error records
are retried. New records are written after every model call using an atomic
temporary-file replacement, so an interrupted run can be restarted with the
same command. Successful records are never overwritten.

Results remain a JSON list with the existing record keys:
`question_id`, `model`, `response`, `latency_s`, `input_tokens`,
`output_tokens`, `cost_usd`, `status`, `params`, and `error` on failed
records.

## Free-tier limits

Cohere trial keys allow 20 requests per minute and 1,000 calls per month. The
runner enforces a minimum interval of 3.2 seconds between Cohere calls and
prints the planned Cohere call count before starting. Use `--max-calls` to
stop a run at a hard budget.

Z.AI GLM-4.5-Flash can spend its output budget on reasoning and return empty
content. The runner uses `max_tokens=4096` for Z.AI and retries an empty answer
once with up to 8192 tokens. The `thinking.type` field is documented by Z.AI
(`https://docs.bigmodel.cn/cn/guide/models/free/glm-4.5-flash`), but the
LiteLLM Z.AI provider documentation
(`https://docs.litellm.ai/docs/providers/zai`) does not document passing that
parameter, so the runner does not send it.

Rate-limit responses (HTTP 429) are retried with exponential backoff.
Authentication, payment-required, and permission errors (401/402/403) stop the
run immediately with a clear message, while the partial results already saved
remain resumable.

## Recommended first real test

```bash
python -m src.benchmark.runner --dry-run --models groq,zai,cohere --limit 3
python -m src.benchmark.runner --real --models groq,zai,cohere --limit 3
```

The first command does not call any API. The second sends nine real requests
and saves `results/responses/benchmark_responses.json`.

# LoRA fine-tuning of a small pairwise judge

Experiment run in Google Colab, separate from the main pipeline: can fine-tuning bring a small local model closer to human preferences?

Author: Salwa.

Notebook: `judge_finetuning_pairwise.ipynb`.

## Setup

| Item | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Data | [`nvidia/HelpSteer2`](https://huggingface.co/datasets/nvidia/HelpSteer2), preference split, English, CC-BY-4.0 |
| Size | 8,677 training and 448 validation examples; training inputs over 3,000 tokens skipped |
| Labels | `preference_strength` < 0: A, > 0: B, 0: tie |
| Prompt | `build_pairwise_prompt` from `src/judge/prompts.py`, with no reference answer available |
| LoRA | r = 16, alpha 32, dropout 0.05, on q/k/v/o projections |
| Training | one pass, learning rate 1e-4, gradient accumulation 8, free T4 GPU |
| Metric | share of examples where the model's choice (A, B or tie) equals the human label |

## Results (448 validation examples)

| | Agreement | Predicted A / B / tie |
|---|---|---|
| Human labels | | 162 / 190 / 96 |
| Always "B" | 42.4% | 0 / 448 / 0 |
| Before fine-tuning | 43.1% | 77 / 364 / 7 |
| After fine-tuning | **53.8%** | 78 / 302 / 68 |

## How to run

Open the notebook in Colab, select a T4 GPU and run the cells in order. The session is temporary: download the trained adapter before closing it. If a cell mounts Google Drive, it can be skipped.

The adapter (`judge_lora.zip`) is kept outside git.

## Limitations

- Single run with one seed, English only, small model.
- No reference answer, unlike the main judge.
- Not integrated into the pipeline and not compared with the Qwen 3.8 judge on the same data.
- The model still disagrees with the human label on almost half of the examples.

# Clean Uncertainty Pilot — FAU 20-Sample Run

## Date

2026-09-18

## Purpose

Clean uncertainty evaluation on the frozen 20-sample GQA pilot.

## Dataset

- Exactly 20 frozen final samples from `origin/ashmita` were used.
- No resampling, filtering, or replacement of any sample.

## Model

- Model ID: `Qwen/Qwen2.5-VL-3B-Instruct`
- Exact revision: `c747f21f03e7d0792c30766310bd7d8de17eeeb3`

## Frozen Generation Configuration

- dtype: `bfloat16`
- do_sample: `false`
- num_beams: `1`
- max_new_tokens: `16`

## Uncertainty Methodology

- Raw per-step logits were used (`output_logits=True`).
- Probabilities calculated over the full vocabulary in float32.
- Predictive entropy uses the natural logarithm and is measured in nats.
- Special tokens are preserved in per-step output but excluded from aggregate
  answer metrics.
- `generated token == raw-logit argmax` validation passed for all generation
  steps across all 20 samples.

## FAU Execution

- Slurm job: `4271361`
- Node: `a0321`
- GPU: NVIDIA A40
- Total runtime: 113 seconds
- Model and processor were loaded once and reused for all 20 samples.

## Results

- Results directory: `results/clean_pilot/`
- Summary: `results/clean_pilot/summary.csv`
- All 20 samples completed successfully.
- No dataset files were modified.

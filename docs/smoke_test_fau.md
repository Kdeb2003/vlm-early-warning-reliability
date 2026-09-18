# FAU Smoke Test — Completed Milestone

## Date

2026-09-18

## Smoke-Test Sample

- Image ID: `2353402`
- Question ID: `0121906`
- Question: `Which kind of vehicle is it?`
- Ground truth: `train`

## Model

- Model ID: `Qwen/Qwen2.5-VL-3B-Instruct`
- Exact revision: `c747f21f03e7d0792c30766310bd7d8de17eeeb3`

## Frozen Generation Configuration

- dtype: `bfloat16`
- do_sample: `false`
- num_beams: `1`
- max_new_tokens: `16`
- Quantization: none
- Training/fine-tuning: none

## FAU Execution Environment

- GPU: NVIDIA A40
- Python: 3.12.0
- PyTorch: 2.14.0+cu130
- Transformers: 5.17.0
- Accelerate: 1.15.0
- Pillow: 12.3.0
- PyYAML: 6.0.3

## Result

- Generated answer: `train`
- Ground truth: `train`
- Result JSON: `results/smoke_test/2353402_0121906.json`

## Operational Note: Hugging Face Download Path

The Slurm compute node could not download the large model weight shards due to
outbound networking/Xet-CDN connectivity restrictions on that node. The model
snapshot (same model ID and revision) was instead downloaded on the Alex login
node into the shared Hugging Face cache. Compute-node inference then ran with
`HF_HUB_OFFLINE=1` against that pre-populated cache. The model ID and revision
were not changed at any point.

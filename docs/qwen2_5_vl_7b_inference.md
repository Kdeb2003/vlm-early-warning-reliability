# Qwen2.5-VL-7B controlled replication

Second-model replication of the finalized Qwen2.5-VL-3B pilot. Everything
scientific is frozen and shared with the 3B run; only the model differs.

| Item | Value |
|---|---|
| Model | `Qwen/Qwen2.5-VL-7B-Instruct` |
| Revision | `cc594898137f460bfe9f0759e9844b3ce807cfb5` (pinned; never `main`) |
| Config | `configs/qwen2_5_vl_7b.yaml` (identical to `qwen2_5_vl_3b.yaml` except `model_id`/`revision`; the runner enforces this) |
| Runner | `scripts/run_qwen2_5_vl_7b.py` |
| Slurm | `slurm/qwen2_5_vl_7b_full_run.sbatch` (one A40, offline, WORK HF cache) |
| Output | `results/qwen2_5_vl_7b/` |

## Conditions (260)

20 clean + blur / darkness / Gaussian noise / JPEG recompression, each at
mild / medium / severe for the same 20 frozen GQA samples. Inputs are the
existing frozen images; nothing is regenerated. Order is deterministic:
clean (frozen clean-manifest order), then blur, dark, noise, jpeg, each in
committed manifest row order.

## What is reused unchanged from the 3B code

- `run_clean_pilot.process_sample` — prompt, processor, greedy generation
  (`do_sample=False`, `num_beams=1`, `max_new_tokens=16`, inherited checkpoint
  `repetition_penalty=1.05`), generated token == argmax of processed
  `outputs.scores` at every step, raw-`outputs.logits` float32 probabilities and
  natural-log entropy, special-token exclusion.
- `run_blur_pilot.derive_extra_metrics` — `max_predictive_entropy`, `mean_token_nll`.
- `load_{blur,dark,noise,jpeg}_manifest` and the clean `load_manifest` — row
  counts, severities, frozen corruption parameters, file existence/format.
- `analyze_blur_trajectories.normalize_answer` — frozen Analysis B normalization.

## Input integrity

- Clean images: SHA-256 must equal `source_sha256` in `data/pilot/jpeg_manifest.csv`.
- Blur/dark/noise PNGs: SHA-256 must equal `data/pilot/checksums/*_png_sha256.txt`
  (byte-identical copies of the checksum records shipped inside the original
  FAU image-transfer archives).
- JPEG: SHA-256 must equal the manifest's `output_sha256`.
- Questions/ground truths of every corruption row must equal the clean manifest.

The clean images and clean manifest are not committed (project policy); on FAU
they are `~/vlm-ewr-pilot20/data/` and are passed via `--clean-image-dir` /
`--clean-manifest`.

## Result files

`results/qwen2_5_vl_7b/{clean_pilot,blur_pilot/<sev>,dark_pilot/<sev>,noise_pilot/<sev>,jpeg_pilot/<sev>}/<image_id>_<question_id>.json`
keep the 3B field names and order, then add: condition identity, input
`image_sha256`, `normalized_generated_answer`, `normalized_ground_truth`,
`is_correct`, generation kwargs, checkpoint generation config and run
provenance. Clean records additionally carry `max_predictive_entropy` and
`mean_token_nll` (same formulas as the corruption runners). Each family
directory gets a `summary.csv` with the exact 3B columns; the root gets
`summary_all_conditions.csv` (260 rows). `preflight/` holds the CPU-only
preflight report; `run_logs/` holds per-job provenance.

## Preflight and resume

```
python scripts/run_qwen2_5_vl_7b.py --preflight \
    --clean-manifest ~/vlm-ewr-pilot20/data/manifest.csv \
    --clean-image-dir ~/vlm-ewr-pilot20/data
```

loads no model weights. The production run repeats the same validation, then
loads processor and model once. Existing results are skipped only if they are
complete and consistent with the exact condition, model, revision, generation
settings and input hash (metrics are re-derived from `per_step`); anything
malformed or inconsistent, leftover `*.tmp` files, or unexpected JSON files stop
the run. Results are written atomically. Summaries are written only when all 260
results are valid and are never silently overwritten.

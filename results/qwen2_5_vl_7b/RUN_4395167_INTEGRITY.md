# Qwen2.5-VL-7B production run 4395167 — integrity record

Factual execution and integrity record for the final 260-condition
Qwen2.5-VL-7B run. It contains no scientific analysis or interpretation.

| Item | Value |
|---|---|
| Model | `Qwen/Qwen2.5-VL-7B-Instruct` |
| Model revision | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| dtype | bfloat16 |
| Production-code commit | `47088dcf7b6bdc704767c4164200b6edfaac886e` (branch `kushal-7b-inference`) |
| Runner | `scripts/run_qwen2_5_vl_7b.py` via `slurm/qwen2_5_vl_7b_full_run.sbatch` |
| Slurm job | 4395167 (FAU NHR Alex, partition a40) |
| Node / GPU | a1623 / NVIDIA A40 (one GPU) |
| Submitted / started / ended | 2026-09-28 13:49:11 / 13:49:27 / 13:52:29 CEST |
| Slurm state / exit code | COMPLETED / 0:0 |
| Model loads | 1 (processor and model loaded once; 260 sequential `process_sample` calls) |
| Resume | not required (0 existing results skipped; 260 run) |
| Output directory | `results/qwen2_5_vl_7b/` |
| Record date | 2026-09-28 |

## Result counts

| Condition set | mild | medium | severe | total |
|---|---|---|---|---|
| clean | – | – | – | 20 |
| blur | 20 | 20 | 20 | 60 |
| dark | 20 | 20 | 20 | 60 |
| noise | 20 | 20 | 20 | 60 |
| jpeg | 20 | 20 | 20 | 60 |
| **total** | | | | **260** |

## Integrity checks (re-run on 2026-09-28 after the job)

- Plan hash: `8f2f5e25a0a9027594c1f6621a29ff2a873a49db7b3dd2d2f8857995d249dd69`
  (equal to the committed `preflight/preflight_report.json`; all 260 input
  images re-verified by SHA-256).
- All 260 result JSONs pass the runner's `validate_existing_result`: condition
  identity, model id/revision, dtype, frozen generation settings, prompt,
  input image SHA-256, corruption metadata, per-step consistency, all
  uncertainty metrics re-derived exactly from stored per-step data, and
  normalization/correctness fields.
- Processed-score greedy validation (generated token == argmax of processed
  `outputs.scores` at every step, including EOS): 0 mismatches (any mismatch
  would have stopped the run).
- Checkpoint `repetition_penalty` 1.05 inherited, not overridden, in all 260.
- Non-finite (NaN/Inf) numeric values: 0.
- Malformed / missing / extra / duplicate results: 0 / 0 / 0 / 0.
  Leftover temporary files: 0.
- Summary CSVs (`clean_pilot`, `blur_pilot`, `dark_pilot`, `noise_pilot`,
  `jpeg_pilot` `summary.csv`, and `summary_all_conditions.csv`) regenerate
  byte-identically from the 260 validated JSONs; `summary_all_conditions.csv`
  has 260 data rows whose condition keys equal the preflight plan, in order.
- No 3B result, manifest, checksum record, input image, package or model
  cache was modified by the run.

## Files

`SHA256SUMS_4395167.txt` (this directory) lists SHA-256 checksums, with paths
relative to the repository root, for the 260 result JSONs, the six summary
CSVs, `preflight/preflight_report.json`, the run log
`run_logs/run_2026-09-28T115018.635370Z_4395167.json`,
`slurm_logs/q7b_full_4395167.out`, `slurm_logs/q7b_full_4395167.err` and this
file. Verify from the repository root with
`sha256sum -c results/qwen2_5_vl_7b/SHA256SUMS_4395167.txt`
(on a checkout that preserves bytes, i.e. without CRLF conversion).

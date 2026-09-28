# FAU/Alex execution provenance — Qwen2.5-VL-3B pilot

This directory documents how the original `Qwen/Qwen2.5-VL-3B-Instruct`
experiment (clean pilot plus the Gaussian blur, darkness, Gaussian noise and
JPEG recompression corruption pilots) was executed on the FAU NHR **Alex**
cluster (`alex1.nhr.fau.de`, account `v123be30`).

The scientific results themselves are **not** here. They are already tracked
elsewhere in the repository (`results/clean_pilot/`, `results/blur_pilot/`,
`results/dark_pilot/`, `results/noise_pilot/`, `results/jpeg_pilot/`). The
files below exist only for reproducibility and provenance: they were
previously present only on FAU, and FAU account access expires on
**29 September 2026**.

All files were copied byte-for-byte (verified with `cmp`) from the FAU
working copy on 28 September 2026. Original filenames are preserved.

## Contents

| Path | What it is | Original FAU location |
|---|---|---|
| `job_scripts/*.sbatch` (7) | Slurm batch scripts used to submit the 3B jobs | `~/vlm-ewr-repo/` (untracked) |
| `slurm_logs/*.out`, `*.err` (14) | Slurm stdout/stderr of those jobs | `~/vlm-ewr-repo/slurm_logs/` (untracked) |
| `run_notes/blur_pilot_FAILED_4290488/README.txt` | Explanation of the failed first blur run | `~/vlm-ewr-repo/results/blur_pilot_FAILED_4290488/` |
| `run_notes/blur_pilot_regression_test_2385984_medium/README.txt` | Regression test of the greedy-decoding validation fix | `~/vlm-ewr-repo/results/blur_pilot_regression_test_2385984_medium/` |
| `diagnostics/regression_diagnostic.py` | Read-only diagnostic used to investigate the blur failure | `~/vlm-ewr-transfer/` |
| `validation/*.py` (5) | Ad-hoc JPEG pilot validation / path-diagnosis scripts | `~/vlm-ewr-jpeg-transfer/` |
| `environment/vlm_ewr_environment_20260928.txt` | Software environment snapshot | `~/vlm_ewr_environment_20260928.txt` |

The scripts in `diagnostics/` and `validation/` are archived as-is. They
assume they are run from the FAU repository layout (e.g. relative
`data/pilot/...` paths or `~/vlm-ewr-repo`) and are not part of the frozen
pipeline in `scripts/`.

## Slurm jobs (as recorded in the logs)

| Job ID | Log prefix | Purpose | Git HEAD at run | Node | Outcome |
|---|---|---|---|---|---|
| 4290488 | `blur_pilot` | Blur smoke test + first full run | `450a0fb` | a0224 | Smoke exit 0; full run **failed** (exit 1), see `run_notes/` |
| 4298900 | `blur_full` | Blur full run (60 conditions) | `c684937` | a0426 | exit 0 |
| 4311083 | `dark_full` | Darkness full run | `8abfb91` | a0429 | exit 0 |
| 4311309 | `noise_smoke` | Noise smoke test | `5c14c5b` | a0122 | exit 0 |
| 4311405 | `noise_full` | Noise full run | `911ae49` | a0429 | exit 0 |
| 4311697 | `jpeg_smoke` | JPEG smoke test | `ac271d7` | a0429 | exit 0 |
| 4311790 | `jpeg_full` | JPEG full run | `aba476d` | a0429 | exit 0 |

The four successful full runs (4298900, 4311083, 4311405, 4311790) each
record an NVIDIA A40 in the GPU-utilisation section of their `.out` log.

## Environment snapshot

`environment/vlm_ewr_environment_20260928.txt` records the existing FAU
virtual environment `~/venvs/vlm-ewr` as it was on **28 September 2026**
(Python 3.12.0, torch 2.14.0+cu130, transformers 5.17.0, full `pip freeze`).
It was generated on the login node by calling the venv's Python directly;
nothing was installed or upgraded. Because the login node has no GPU, it
reports `cuda_available False` there; the CUDA/GPU lines recorded by the
actual compute-node jobs are appended at the end of the file. The snapshot
was taken after the 3B jobs ran (22–24 Sep 2026); no evidence was found of
the venv being modified in between, but this was not independently proven.

## Material intentionally NOT committed

Large and raw material was deliberately kept out of Git and backed up
separately. The following archives were created/verified on FAU, copied to
the project owner's local machine, and their SHA-256 hashes were reported to
match the FAU originals:

| Archive (FAU path) | Bytes | SHA-256 |
|---|---|---|
| `~/vlm_ewr_clean_pilot_backup_20260928.tar.gz` (20 clean GQA images + `manifest.csv`) | 863827 | `cdf4fdf39afbd43e80e7597b28ca47e062c886560739c54ce45d95f2ad2c6550` |
| `~/vlm-ewr-transfer/vlm_blur_pilot_pngs.tar.gz` | 10874640 | `e237d4cad8959a1f71275a108e04d1e320057fb6efc96dd5408c96f729e34401` |
| `~/vlm-ewr-dark-transfer/vlm_dark_pilot_pngs.tar.gz` | 15660856 | `1d68fd135e03f29d3a397f2de219480e470f383bb3cf01e2622875ef413308b0` |
| `~/vlm-ewr-noise-transfer/vlm_noise_pilot_pngs.tar.gz` | 34002852 | `ca4afc55e8d69a22b63712e808539620db2d3390405390524d0c4be9c4c1ca7a` |
| `~/vlm-ewr-jpeg-transfer/vlm_jpeg_pilot_jpgs.tar.gz` | 1547244 | `9c5ef384d8a01163aca989abe3db7e9c132f64d6b02a5f6d12bb67d3d8d7c240` |
| `~/vlm_ewr_fau_provenance_backup_20260928.tar.gz` (sbatch, logs, failed/smoke/regression run outputs, FAU-only scripts) | 39599 | `b7c07dbab86e3ec8b28065a9d5d49563c9db8e6773a65ebad67daabe11e9888f` |
| `~/vlm_ewr_environment_20260928.txt` | 3604 | `2b28aa5299373f352fb690c3103e75b7c5262b9bdd1ce65ae4722aba6412ed7a` |

Not in Git by design: the 240 corruption images, the 20 clean GQA images,
partial failed-run JSONs, smoke-run JSONs, Hugging Face model caches and
Python environments.

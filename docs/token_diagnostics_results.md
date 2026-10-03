# Token-Diagnostics Production Results

## 1. Purpose

Token diagnostics extend the frozen VLM corruption experiment (clean + blur,
dark, noise, JPEG at three severities) with per-generated-step raw and
processed candidate-distribution data: for every generated step, the chosen
token and the top-20 candidates of both the raw (`outputs.logits`) and the
processed (`outputs.scores`) next-token distribution. Decoding, prompts,
images and conditions are the frozen ones; see
[`token_diagnostics.md`](token_diagnostics.md) for the implementation, gates
and field definitions.

## 2. Frozen implementation

| | |
|---|---|
| Branch | `kushal-token-diagnostics` |
| Instrumentation commit | `722875e83b5cccf41c9911a1db742dc7ef14ae63` |
| Runner | `scripts/run_token_diagnostics.py` |
| Slurm script | `slurm/token_diagnostics.sbatch` |
| Schema | `result_schema_version = token_diagnostics_v1` |
| Plan | `plan_sha256 = 8f2f5e25a0a9027594c1f6621a29ff2a873a49db7b3dd2d2f8857995d249dd69` |

Both production runs record `git_head = 722875e…` with no tracked modifications.

## 3. Models

| | Model | Revision |
|---|---|---|
| 3B | `Qwen/Qwen2.5-VL-3B-Instruct` | `c747f21f03e7d0792c30766310bd7d8de17eeeb3` |
| 7B | `Qwen/Qwen2.5-VL-7B-Instruct` | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |

## 4. Coverage

| Condition family | Per model |
|---|---|
| clean | 20 |
| blur (mild/medium/severe) | 60 |
| dark (mild/medium/severe) | 60 |
| noise (mild/medium/severe) | 60 |
| JPEG (mild/medium/severe) | 60 |
| **Total** | **260** |

Overall: **520 conditions** (260 × 2 models). The 3B and 7B result trees
contain exactly the same 260 relative condition paths.

## 5. Production jobs

| | Slurm job | GPU |
|---|---|---|
| 3B | 4411612 | NVIDIA A40 |
| 7B | 4411613 | NVIDIA A40 |

Slurm logs: `slurm_logs/token_diag_4411612.{out,err}`,
`slurm_logs/token_diag_4411613.{out,err}`.

## 6. Reproduction result

- **3B: 260/260 reproduced original production bit-for-bit**
- **7B: 260/260 reproduced original production bit-for-bit**

For every condition, generated token ids, answer, the full `per_step` record
and all frozen uncertainty metrics were compared bitwise against the original
production JSON (`results/<family>_pilot/…` for 3B,
`results/qwen2_5_vl_7b/…` for 7B). Each result records the reference path,
its SHA-256 and `production_reference.all_gates_passed = true`.

## 7. Accuracy preserved

| | Exact-match correct |
|---|---|
| 3B | 201/260 |
| 7B | 163/260 |

These are identical to the original production runs; they are a
reproduction check, not a model-quality ranking.

## 8. Generated-step coverage

| | Generated steps (incl. EOS) |
|---|---|
| 3B | 612 |
| 7B | 1159 |

## 9. Stored diagnostics

Per generated step (`step_diagnostics[*]`):

- raw chosen-token probability / logit / rank (plus tied-count)
- raw predictive entropy
- raw top-20 candidates
- raw top-1/top-2 probability and logit margins
- processed chosen-token score / probability / rank
- processed top-20 candidates
- processed top-1/top-2 probability and score margins
- repetition-penalty-set membership per processed candidate
- token metadata (`token_string`, `token_text`, `token_status`), top-k
  boundary-tie flags, vocabulary metadata

Per condition: `answer_level_diagnostics` (min/mean margins over non-special
answer-token steps), plus the frozen answer-level fields and summary metrics.
Each model root also has `summary_all_conditions.csv` (one row per condition).

## 10. Critical mathematical rule

- Raw uncertainty uses `outputs.logits`.
- Processed diagnostics use `outputs.scores`.
- Probabilities are a softmax over the full vocabulary vector, computed
  **before** top-20 selection.
- There is **no** top-20 renormalization; top-20 probabilities do not sum to 1.
- Padded/unassigned token ids are **not** removed from the probability space
  (vector sizes: 151,936 for 3B, 152,064 for 7B; tokenizer: 151,665 ids).

## 11. Result locations

```
results/token_diagnostics/qwen2_5_vl_3b/
results/token_diagnostics/qwen2_5_vl_7b/
    preflight/preflight_report.json
    run_logs/run_<utc>_<jobid>.json
    clean_pilot/<image_id>_<question_id>.json
    {blur,dark,noise,jpeg}_pilot/{mild,medium,severe}/<image_id>_<question_id>.json
    summary_all_conditions.csv
    SHA256SUMS_<jobid>.txt
```

## 12. Integrity

- `SHA256SUMS_<jobid>.txt` per model covers all 263 other files in the root
  (263/263 OK for both models).
- No missing, duplicate or unexpected results; condition indices 0–259 and
  condition keys are unique per model.
- No NaN/Inf in any result JSON or summary CSV.
- No stray temporary files, model weights or caches; no smoke results.
- `run_mode = production` and `production_reference.all_gates_passed = true`
  for all 520 conditions.

The checksums refer to the exact committed bytes (JSON/TXT are LF-terminated;
the two summary CSVs use CRLF row endings as written by Python's `csv` module).
On Windows with `core.autocrlf=true`, checked-out JSON files may receive CRLF
line endings and a local `sha256sum -c` will then fail even though the
committed data is intact; verify against the committed blobs
(`git show HEAD:<path>`) or use a clone with `core.autocrlf=false`. JSON and
CSV parsing is unaffected.

## 13. Scientific boundary

This commit is **data acquisition / instrumentation** only. It does not claim:

- that margin predicts failure,
- that entropy is inferior or superior to any other signal,
- that a warning threshold has been established,
- any early-warning scientific conclusion.

Those belong to later analysis.

## 14. Collaborator handoff

Downstream analysis should:

- treat the production JSONs under `results/token_diagnostics/` as immutable;
- read them into derived analysis tables;
- write analysis outputs outside the production roots;
- preserve the exact condition pairing across 3B and 7B (same relative paths);
- preserve corruption family and severity order (clean, then mild → medium →
  severe within each family).

Start an analysis branch from this handoff base with:

```
git fetch origin
git switch -c <analysis-branch> origin/kushal-token-diagnostics
```

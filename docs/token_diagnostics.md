# Token-level diagnostics (Qwen2.5-VL-3B and -7B)

Data-acquisition re-run of the frozen 260-condition pilot that additionally
records, for every generated step, the chosen token and the top-20 candidates
of the raw and the processed next-token distributions. It adds no scientific
interpretation, thresholds or labels.

| Item | Value |
|---|---|
| Runner | `scripts/run_token_diagnostics.py --model {qwen2_5_vl_3b,qwen2_5_vl_7b}` (one shared implementation) |
| Configs | `configs/qwen2_5_vl_3b.yaml`, `configs/qwen2_5_vl_7b.yaml` (unchanged; 7B must equal 3B except `model_id`/`revision`) |
| Slurm | `slurm/token_diagnostics.sbatch` (one model per job, one A40, offline, explicit `RUN_MODE`) |
| Production output | `results/token_diagnostics/<model_slug>/` (all 260 conditions) |
| Smoke output | `/home/hpc/v123be/v123be30/vlm-ewr-token-smoke/<model_slug>/` (outside the repository) |
| Schema | `result_schema_version = token_diagnostics_v1` |
| Plan | the frozen 260-condition plan, `plan_sha256 = 8f2f5e25a0a9027594c1f6621a29ff2a873a49db7b3dd2d2f8857995d249dd69` |

## Frozen generation (unchanged)

`bfloat16`, `do_sample=False`, `num_beams=1`, `max_new_tokens=16`, the
committed prompt template, and the checkpoint's inherited
`repetition_penalty=1.05` (not overridden; validated at load time).

## How the frozen path stays authoritative

`run_clean_pilot.process_sample` is called unmodified and still produces
`generated_answer`, `generated_token_ids`, `per_step`, the processed-argmax
check and every frozen uncertainty metric. To obtain the tensors it already
computes internally, the runner replaces `generate` on the loaded model
instance with a pass-through wrapper: it forwards the call unchanged, calls the
original `generate` exactly once, keeps references to the prompt `input_ids`
and the returned `GenerateOutput`, and returns that same object. New
diagnostics are computed from the captured `outputs.logits` / `outputs.scores`
only after `process_sample` has returned.

Also reused unchanged: `run_blur_pilot.derive_extra_metrics`,
`run_qwen2_5_vl_7b.build_plan` (manifests, image checksums,
question/ground-truth alignment), `run_qwen2_5_vl_7b.build_result`
(production-compatible base fields), `analyze_blur_trajectories.normalize_answer`.

## Per-step diagnostics (`step_diagnostics`, every generated step incl. EOS)

- **raw** — from `outputs.logits[t][0]` (float32 copy of the bf16 model output):
  `log_softmax` and `exp` over the complete vector (unassigned ids included, no
  filtering, no renormalization), then top-20 selection. Fields: chosen-token
  logit/probability/rank/tied count, predictive entropy (bitwise equal to
  `per_step`), full probability mass, top-1/top-2 probabilities, logits and
  margins, top-20 probability mass, boundary-tie flag, top-20 entries.
- **processed** — from `outputs.scores[t][0]`: the same complete-vector
  softmax and fields with `score` instead of `logit`, plus
  `num_nonfinite_scores` (must be 0) and, per candidate,
  `in_repetition_penalty_token_set` (the id occurs in the sequence given to the
  repetition-penalty processor: prompt `input_ids` + previously generated ids;
  membership only, not a claim that the score changed). No processed entropy is
  computed. Processed values are diagnostic only and never replace the raw
  uncertainty metrics.

### Ranks and ties

- `chosen_token_rank = 1 + #{values > chosen value}` (competition rank).
- `chosen_token_num_tied_others = #{values == chosen value} - 1`.
- `top_k[*].rank` is the ordinal position 1..20 under (descending logit/score,
  ascending token id), from a stable sort of the full vector. Each stored entry
  is certified against the full vector:
  `#{v > v_j} + #{v == v_j and id < id_j} == j - 1`.
- `top_k_boundary_tie`: value at ordinal 20 == value at ordinal 21.
- Margins and top-20 mass are computed from the stored values (plain
  left-to-right double sums), so they re-derive exactly from the JSON.
- Ordering is certified on logits/scores only. Top-k probabilities are read
  from the full-vector softmax at the certified ids and are not separately
  required to be monotone (float32 `exp`/`log_softmax` need not preserve
  order exactly, and such a check would add no integrity guarantee).

### Tokens

`token_string` = `convert_ids_to_tokens` (native piece, as in `per_step`);
`token_text` = `decode([id], skip_special_tokens=False,
clean_up_tokenization_spaces=False)` (incomplete UTF-8 pieces decode to
U+FFFD and are kept as-is). `token_status` is `special` / `added_non_special` /
`regular` / `unassigned_id`. The tokenizer has 151,665 ids; the output vectors
have 151,936 (3B) and 152,064 (7B) entries. Unassigned ids keep their numeric
values with `token_string = token_text = null`.

## Sequence and answer-level fields

- `eos_reached` (final token in `[151645, 151643]`), `hit_max_new_tokens`,
  `stop_reason` (`eos` if EOS was reached, else `max_new_tokens`). EOS before
  the final position, or a stop without EOS before 16 tokens, stops the run.
- `answer_level_diagnostics` aggregate **non-special answer-token steps only**
  (the same step set as every frozen metric; EOS is never included): min/mean
  raw and processed top-1 minus top-2 probability margins, min raw logit
  margin, min processed score margin.

## Hard gates (any failure stops the run; no automatic tolerance)

- Inputs: pinned model id/revision, config equality with the 3B config, prompt,
  frozen plan SHA, all image checksums, snapshot completeness, checkpoint
  `repetition_penalty=1.05` and `eos_token_id`, `HF_HUB_OFFLINE=1`, per-model
  `HF_HUB_CACHE`, transformers 5.17.0, torch 2.14.0+cu130, NVIDIA A40, branch
  `kushal-token-diagnostics` with 0 tracked modifications (untracked files are
  allowed).
- Decoding: exactly one `generate` call per condition with the frozen kwargs;
  `outputs.sequences` starts with the captured prompt ids.
- Raw: vector dimension, finite values, `|sum p - 1| <= 1e-4`, entropy finite
  and `>= -1e-6`, chosen probability and entropy bitwise equal to `per_step`,
  top-k certification.
- Processed: vector dimension, 0 non-finite scores, generated token is rank 1
  and first top-k entry, and the processed vector is **bitwise equal** to the
  Transformers 5.17.0 repetition-penalty rule applied to the raw vector
  (gather at the current sequence ids; `x < 0 -> x * 1.05`, else `x / 1.05`;
  scatter). This proves the penalty is the only active processor.
- Production reproduction, for **every** condition, against the read-only
  production JSON (`results/<family>_pilot/...` for 3B,
  `results/qwen2_5_vl_7b/...` for 7B), floats compared bitwise:
  `generated_token_ids`, `generated_answer`, `num_generated_steps`,
  `num_non_special_answer_tokens`, `excluded_special_token_steps`, the entire
  `per_step`, mean/min generated-token probability, mean predictive entropy,
  `max_predictive_entropy` and `mean_token_nll`, normalized answer and
  correctness. For 3B clean (which does not store the two extra metrics) the
  reference is `derive_extra_metrics(production per_step)`; for 3B corrupted
  and all 7B records the stored values are used and must also equal that
  derivation. The comparison is recorded in `production_reference`.

## Smoke vs. production output roots

| | production (default) | smoke (`--smoke --only KEY ...`) |
|---|---|---|
| Root | `results/token_diagnostics/<model_slug>/` | `/home/hpc/v123be/v123be30/vlm-ewr-token-smoke/<model_slug>/` |
| Conditions | all 260 | only the `--only` keys |
| Summary / SHA256SUMS | written after 260/260 | never |
| `run_mode` / `output_root` in every result, run log and preflight report | `production` / repo-relative root | `smoke` / absolute smoke root |

The two roots are disjoint (the smoke base lies outside the repository; this
is checked, after symlink resolution, at every start). A run reads and resumes
only from its own root, and the validator requires `run_mode` and
`output_root` of every existing file to equal the current invocation's. A
smoke file therefore can never be skipped as, or mistaken for, a production
result; even if copied into the production tree it stops the run. The later
production run executes all 260 conditions, including the smoke conditions.
The smoke root can be archived or deleted without affecting production data.
`--only` without `--smoke`, and `--smoke` without `--only` (except with
`--preflight`), are rejected.

## Files, resume and integrity

```
results/token_diagnostics/<model_slug>/          (smoke root: same layout, no summary/SHA256SUMS)
    preflight/preflight_report.json
    run_logs/run_<utc>_<jobid>.json
    clean_pilot/<image_id>_<question_id>.json
    {blur,dark,noise,jpeg}_pilot/<severity>/<image_id>_<question_id>.json
    summary_all_conditions.csv
    SHA256SUMS_<jobid>.txt
```

Relative result paths equal the production ones. Writes are atomic
(temporary file, fsync, rename) with `allow_nan=False` and a full read-back
validation. Before the model is loaded, every existing result is fully
re-validated (schema, re-derivations, production reproduction); anything
invalid, leftover `*.tmp` files or unexpected JSON files stop the run, and an
existing result is never overwritten. The summary and checksum files are
written only when all 260 results are valid.

## Running

Each root needs its own CPU-only preflight (no model weights; writes only
`<root>/preflight/preflight_report.json`, bound to plan, model, config,
production digest, `run_mode` and `output_root`). Add `--smoke` for the smoke
root:

```
python -B scripts/run_token_diagnostics.py --model qwen2_5_vl_3b --preflight [--smoke] \
    --clean-manifest ~/vlm-ewr-pilot20/data/manifest.csv \
    --clean-image-dir ~/vlm-ewr-pilot20/data
```

GPU runs (one model per job, from the committed implementation). `RUN_MODE`
is mandatory; smoke requires `ONLY_KEYS`, production requires it empty:

```
# smoke: writes only to /home/hpc/v123be/v123be30/vlm-ewr-token-smoke/<MODEL>/
sbatch --export=ALL,RUN_MODE=smoke,MODEL=qwen2_5_vl_7b,EXPECTED_HEAD=$(git rev-parse HEAD),ONLY_KEYS="clean/clean/2353402_0121906 noise/mild/2384946_19834121" slurm/token_diagnostics.sbatch

# production: all 260 conditions into results/token_diagnostics/<MODEL>/
sbatch --export=ALL,RUN_MODE=production,MODEL=qwen2_5_vl_3b,EXPECTED_HEAD=$(git rev-parse HEAD),ONLY_KEYS= slurm/token_diagnostics.sbatch
```

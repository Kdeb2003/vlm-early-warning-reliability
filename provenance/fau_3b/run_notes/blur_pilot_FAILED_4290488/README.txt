Archived partial/failed Gaussian-blur pilot run.

Slurm batch job: 4290488
Result: FAILED (exit code 1), 2026-09-22T12:27:27 -> 12:29:57, node a0224

Failure condition:
  image_id = 2385984
  question_id = 12278988
  severity = medium
  Step 3: generated token id 6008 does not match argmax(raw_step_logits) = 151645

Root cause (confirmed by forensic inspection, see docs/model_selection.md and
docs/uncertainty_metrics.md): the pre-fix validation assertion in
scripts/run_clean_pilot.py compared the generated token against
argmax(raw outputs.logits) instead of argmax(processed outputs.scores).
The pinned checkpoint's generation_config.json sets repetition_penalty=1.05
(inherited, never overridden, active since the original clean baseline),
which is applied as a logits processor during decoding -- so
generate()'s actual token selection can legitimately differ from the raw
logits argmax whenever that processor changes the ranking.

46 of 60 conditions completed successfully before the crash; those partial
JSONs are preserved here unmodified, exactly as produced by job 4290488.
They are NOT part of any validated full run and must not be treated as a
complete or usable blur_pilot result set.

# Phase 2D: early-warning evaluation protocol (pre-registered)

Methods version: `phase2d-methods-v1`. Machine-readable twin: `evaluation_config.json` (same
directory). This protocol was frozen and committed on branch `kushal-3b-7b-analysis` on top of
`2d4e0dd7123de0cdf2add77b95604906bbef3620` **before any warning-performance value was calculated**. No AUROC, AUPRC,
threshold, precision, recall, false-alarm count, performance difference or bootstrap interval
exists at the time of this commit. Only structural supports (row, class and cluster counts) are
recorded here.

## 1. Inputs

Committed Phase-2C tables in `results/3b_7b_comparison/phase2c_prefailure/` (IDs read as strings; `question_id` keeps leading zeros).
The evaluator must stop if any SHA-256 (LF bytes) differs from the value recorded in
`PHASE2C_VALIDATION.md`:

| File | Rows | SHA-256 (LF bytes) |
|---|---|---|
| `future_failure_opportunities.csv` | 360 | `31445c144420429dc5d978e405092d3237f04a2b826b3fcc1263bd98ddcc0f5d` |
| `one_step_opportunities.csv` | 360 | `62e2d507d9f59c73b75ddd6d3ed3ac9910c8e17bce643dd0c5138ba681707696` |
| `prefailure_events.csv` | 36 | `e437e25009e5fce39d3d69cb990d6de5267c368d6b2605c99019b8b3b1a04faa` |
| `prefailure_stages.csv` | 72 | `5e1edcfc512c404e7f33cd5f509f5898f89a1a45c17082468ed02c086958a514` |

Correctness is the frozen exact-match protocol (lowercase, strip, delete `string.punctuation`,
collapse whitespace, exact equality). "Failure" means an exact-match C->W transition. No semantic
equivalence, substring or synonym matching, LLM judging or manual relabeling is used.

## 2. Cluster universe and eligible-cluster correction

The original frozen sample universe has **20** samples. The clustering and resampling unit is
`sample_group_key` = `image_id/question_id`. The universe, in its frozen lexicographic order
(the order indexed by the bootstrap draw matrix), and eligibility per model:

| index | sample_group_key | 3B has eligible rows | 7B has eligible rows |
|---|---|---|---|
| 0 | `2327964/17195070` | yes | yes |
| 1 | `2332903/06318632` | yes | yes |
| 2 | `2334989/11156376` | yes | yes |
| 3 | `2340293/01575935` | yes | yes |
| 4 | `2342823/12947933` | yes | yes |
| 5 | `2349790/06838033` | yes | yes |
| 6 | `2352009/05925312` | yes | yes |
| 7 | `2352191/13664499` | yes | yes |
| 8 | `2353402/0121906` | yes | yes |
| 9 | `2353910/08771781` | yes | yes |
| 10 | `2370567/16246462` | yes | yes |
| 11 | `2372563/14618469` | yes | yes |
| 12 | `2372873/0689015` | yes | yes |
| 13 | `2384946/19834121` | yes | no |
| 14 | `2385984/12278988` | no | no |
| 15 | `2400861/08223880` | yes | yes |
| 16 | `2401001/14289605` | yes | yes |
| 17 | `2406719/07490126` | yes | yes |
| 18 | `2410522/05831963` | yes | yes |
| 19 | `713470/141034863` | no | no |

The opportunity tables contain **18** distinct `sample_group_key` values overall: **3B = 18**,
**7B = 17**. Samples `2385984/12278988` and `713470/141034863` are never exact-match correct at
clean, mild or medium for either model; 7B additionally has no currently-correct stage for
`2384946/19834121`. A sample with no eligible currently-correct stage contributes no rows for the
corresponding model. Bootstrap draws nevertheless come from the full original 20-sample universe,
to preserve the study design and to allow one paired draw for both models.

## 3. Targets

**Primary target: `target_next_stage_failure`** (`one_step_opportunities.csv`). Eligible
population: currently-correct FROM stages of adjacent transitions (clean->mild, mild->medium,
medium->severe). Positive = C->W; negative = C->C; W->W and W->C are excluded. Fixed one-step
horizon.

**Secondary target: `target_future_c_to_w`** (`future_failure_opportunities.csv`). Eligible
population: currently-correct clean, mild and medium stages. Positive = a later C->W exists in the
same trajectory; negative = no later C->W exists. It is secondary because the horizon differs by
current stage: clean = 3, mild = 2, medium = 1 remaining steps (`ctx_remaining_steps`).
Stage-stratified reporting (current stage / remaining steps) is the preferred future-target
report; the pooled future-target result is secondary and must state that horizons are mixed. At
medium, the future target has identical rows and labels to the one-step target, so those results
are not independent. Sample-level clustering is unchanged for both targets.

## 4. Signal hierarchy

Fixed metric order (used in every table): 1. `mean_generated_token_probability`,
2. `min_generated_token_probability`, 3. `mean_predictive_entropy`, 4. `max_predictive_entropy`,
5. `mean_token_nll`.

- **Primary signal set:** the five raw current-stage metrics (`pred_{metric}`), evaluated on all
  eligible primary one-step rows (clean, mild, medium).
- **Secondary A:** delta from own clean (`pred_{metric}_delta_from_clean`); mild and medium current
  stages only.
- **Secondary B:** delta from the immediately previous stage (`pred_{metric}_delta_from_previous`);
  mild and medium current stages only.
- **Required comparator:** raw current-stage metrics evaluated on the SAME mild + medium rows as the
  delta analyses, so that raw and delta signals are compared on identical rows.

Clean rows are never used for delta signals, and delta-from-previous is never imputed at clean.
**At mild, `delta_from_clean` == `delta_from_previous` for all five metrics** (the previous stage
is clean). The two delta families therefore differ only at medium; stage-specific mild delta
results are identical by construction and are not independent evidence.

## 5. Risk orientation

Canonical source values are unchanged. For evaluation only, the score is `sign * value`; a higher
score means greater hypothesized failure risk. Deltas are `current - reference`, so a fall in
probability (negative delta) maps to a higher score.

| representation | source column | evaluation score |
|---|---|---|
| raw | `pred_mean_generated_token_probability` | -value |
| raw | `pred_min_generated_token_probability` | -value |
| raw | `pred_mean_predictive_entropy` | +value |
| raw | `pred_max_predictive_entropy` | +value |
| raw | `pred_mean_token_nll` | +value |
| delta_from_clean | `pred_mean_generated_token_probability_delta_from_clean` | -delta |
| delta_from_clean | `pred_min_generated_token_probability_delta_from_clean` | -delta |
| delta_from_clean | `pred_mean_predictive_entropy_delta_from_clean` | +delta |
| delta_from_clean | `pred_max_predictive_entropy_delta_from_clean` | +delta |
| delta_from_clean | `pred_mean_token_nll_delta_from_clean` | +delta |
| delta_from_previous | `pred_mean_generated_token_probability_delta_from_previous` | -delta |
| delta_from_previous | `pred_min_generated_token_probability_delta_from_previous` | -delta |
| delta_from_previous | `pred_mean_predictive_entropy_delta_from_previous` | +delta |
| delta_from_previous | `pred_max_predictive_entropy_delta_from_previous` | +delta |
| delta_from_previous | `pred_mean_token_nll_delta_from_previous` | +delta |

The raw same-row comparator uses the raw orientation. Orientation is fixed here and is never
chosen from observed performance. AUROC is never flipped after calculation; an AUROC below 0.5 is
reported as observed (< 0.5). Ties count 0.5 in the Mann-Whitney interpretation.

## 6. Model separation

3B and 7B are evaluated separately. Raw uncertainty values are never pooled across models, no
common raw threshold is used, and no cross-model standardization is applied. Cross-model
comparison compares performance statistics only (Section 9).

## 7. Performance metrics

- **AUROC:** Mann-Whitney probability that a random positive row receives a higher evaluation
  score than a random negative row, with tied scores counted as 0.5 (midrank). Primary statistic.
- **AUPRC / average precision:** step-function precision-recall curve with tied scores grouped:
  AP = sum over distinct score thresholds (descending) of (R_k - R_(k-1)) * P_k.
- **Positive prevalence** (positive / n) is the no-skill PR baseline and is always shown beside
  AUPRC (primary populations: 3B 17/198, 7B 19/162). AUPRC
  differences between models are not interpreted without noting their different prevalences.

Every estimate also records n, positive count, negative count, number of eligible clusters,
number of positive clusters, and valid/invalid bootstrap replicate counts.

## 8. Cluster bootstrap

- Seed **20260929**; **B = 10000** replicates; confidence level 0.95.
- Draw matrix: `numpy.random.Generator(numpy.random.PCG64(20260929)).integers(0, 20, size=(10000, 20))`;
  entries index the frozen 20-sample universe (Section 2).
- Each replicate: (1) sample 20 original `sample_group_key` clusters with replacement; (2) retain
  all eligible rows of every selected cluster; (3) a cluster selected k times contributes all its
  eligible rows k times; (4) calculate the statistic.
- The SAME draw matrix is used for all five metrics, all signal representations, AUROC and
  AUPRC, both targets, all populations, 3B, 7B and the paired cross-model differences.
- A replicate is invalid for an estimate if either class is absent. Invalid replicates are
  counted and recorded for every estimate and excluded from the interval.
- 95% percentile interval: 2.5th and 97.5th percentiles of the valid replicates
  (`numpy.percentile`, `method='linear'`). The point estimate comes from the full observed data.
- If valid_replicates / 10000 < 0.95 the interval is reported as **not estimable**; the validity
  counts are always reported.
- With only 20 clusters, percentile intervals may have less than nominal coverage.

## 9. Paired cross-model comparison

The same bootstrap draw is applied to 3B and 7B. Differences are oriented **7B - 3B**. The
primary paired comparison is the AUROC difference for the primary family (P1, five metrics). The
AUPRC difference is descriptive only, because prevalence differs between models. A paired
replicate is valid only when both model-specific statistics are valid in that replicate; the same
0.95 validity rule applies. A difference is computed only for populations where both models meet
the stage-support rule.

3B and 7B eligible populations differ because eligibility is conditioned on each model being
currently exact-match correct. Therefore cross-model performance differences do not compare
identical sets of rows.

## 10. Stage-support rule

An estimate (AUROC/AUPRC) is produced only when ALL hold: positive rows >= 5, negative rows >= 5,
positive sample clusters >= 4. Otherwise support is reported and performance = not estimated. The
rule is binding for stage-specific populations (all pooled populations meet it). All qualifying
stage-specific estimates are exploratory.

## 11. Frozen structural supports

Counted from the committed Phase-2C tables. `positives with 5+ token failure response` counts
positive rows whose (next or later) C->W failure response has >= 5 non-special answer tokens.

### One-step target (`target_next_stage_failure`)

| population | stages | model | n | positive | negative | eligible clusters | positive clusters | positives with 5+ token failure response | support rule |
|---|---|---|---|---|---|---|---|---|---|
| all_eligible | clean+mild+medium | 3B | 198 | 17 | 181 | 18 | 9 | 0 | met |
| all_eligible | clean+mild+medium | 7B | 162 | 19 | 143 | 17 | 9 | 15 | met |
| delta_eligible | mild+medium | 3B | 130 | 15 | 115 | 18 | 9 | 0 | met |
| delta_eligible | mild+medium | 7B | 106 | 15 | 91 | 17 | 9 | 11 | met |
| clean | clean | 3B | 68 | 2 | 66 | 17 | 1 | 0 | NOT met: support only |
| clean | clean | 7B | 56 | 4 | 52 | 14 | 3 | 4 | NOT met: support only |
| mild | mild | 3B | 69 | 8 | 61 | 18 | 5 | 0 | met |
| mild | mild | 7B | 57 | 8 | 49 | 17 | 7 | 7 | met |
| medium | medium | 3B | 61 | 7 | 54 | 16 | 5 | 0 | met |
| medium | medium | 7B | 49 | 7 | 42 | 16 | 6 | 4 | met |

### Future target (`target_future_c_to_w`)

| population | stages | model | n | positive | negative | eligible clusters | positive clusters | positives with 5+ token failure response | support rule |
|---|---|---|---|---|---|---|---|---|---|
| all_eligible | clean+mild+medium | 3B | 198 | 36 | 162 | 18 | 9 | 0 | met |
| all_eligible | clean+mild+medium | 7B | 162 | 36 | 126 | 17 | 9 | 27 | met |
| delta_eligible | mild+medium | 3B | 130 | 22 | 108 | 18 | 9 | 0 | met |
| delta_eligible | mild+medium | 7B | 106 | 22 | 84 | 17 | 9 | 15 | met |
| clean | clean | 3B | 68 | 14 | 54 | 17 | 8 | 0 | met |
| clean | clean | 7B | 56 | 14 | 42 | 14 | 6 | 12 | met |
| mild | mild | 3B | 69 | 15 | 54 | 18 | 9 | 0 | met |
| mild | mild | 7B | 57 | 15 | 42 | 17 | 9 | 11 | met |
| medium | medium | 3B | 61 | 7 | 54 | 16 | 5 | 0 | met |
| medium | medium | 7B | 49 | 7 | 42 | 16 | 6 | 4 | met |

Summary of the frozen supports: one step 3B 198 / 17 / 181 and 7B 162 / 19 / 143 (total /
positive / negative); delta-eligible one step 3B 130 / 15 / 115 and 7B 106 / 15 / 91; future
target 3B 198 / 36 / 162 and 7B 162 / 36 / 126; delta-eligible future 3B 130 total / 22
positive and 7B 106 total / 22 positive. `delta_eligible` rows are also the rows of the required
raw comparator.

## 12. Pre-registered analysis plan

Each entry is evaluated for both models, all five metrics in the fixed order, AUROC and AUPRC,
subject to the stage-support rule, with paired 7B - 3B differences where both models qualify.

| id | tier | target | signal family | population | exploratory | note |
|---|---|---|---|---|---|---|
| P1 | primary | one_step | raw | all_eligible (clean+mild+medium) | no | Primary pre-specified family: 5 metrics x 2 models = 10 estimates. |
| S1-clean | secondary | one_step | raw | clean (clean) | yes | Stage-specific; subject to the stage-support rule. |
| S1-mild | secondary | one_step | raw | mild (mild) | yes | Stage-specific; subject to the stage-support rule. |
| S1-medium | secondary | one_step | raw | medium (medium) | yes | Stage-specific; subject to the stage-support rule. |
| S2 | secondary | one_step | delta_from_clean | delta_eligible (mild+medium) | no | Secondary A. |
| S3 | secondary | one_step | delta_from_previous | delta_eligible (mild+medium) | no | Secondary B. |
| S4 | secondary | one_step | raw_same_rows_comparator | delta_eligible (mild+medium) | no | Required comparator for S2/S3 (identical rows). |
| S5-delta_from_clean-mild | secondary | one_step | delta_from_clean | mild (mild) | yes | At mild, delta_from_previous is identical to delta_from_clean by construction. |
| S5-delta_from_clean-medium | secondary | one_step | delta_from_clean | medium (medium) | yes | Stage-specific. |
| S5-delta_from_previous-mild | secondary | one_step | delta_from_previous | mild (mild) | yes | At mild, delta_from_previous is identical to delta_from_clean by construction. |
| S5-delta_from_previous-medium | secondary | one_step | delta_from_previous | medium (medium) | yes | Stage-specific. |
| F1-clean | secondary | future | raw | clean (clean) | yes | Horizon: remaining_steps = 3. |
| F1-mild | secondary | future | raw | mild (mild) | yes | Horizon: remaining_steps = 2. |
| F1-medium | secondary | future | raw | medium (medium) | yes | Horizon: remaining_steps = 1; identical rows and labels to S1-medium (not independent). |
| F2 | secondary | future | raw | all_eligible (clean+mild+medium) | no | Pooled future target; horizons mixed (remaining_steps 1-3). |
| F3 | secondary | future | delta_from_clean | delta_eligible (mild+medium) | no | Horizons mixed (remaining_steps 1-2). |
| F4 | secondary | future | delta_from_previous | delta_eligible (mild+medium) | no | Horizons mixed (remaining_steps 1-2). |
| F5 | secondary | future | raw_same_rows_comparator | delta_eligible (mild+medium) | no | Required comparator for F3/F4; horizons mixed (1-2). |
| F6-delta_from_clean-mild | secondary | future | delta_from_clean | mild (mild) | yes | At mild, delta_from_previous is identical to delta_from_clean by construction. |
| F6-delta_from_clean-medium | secondary | future | delta_from_clean | medium (medium) | yes | Identical rows and labels to S5 at medium (not independent). |
| F6-delta_from_previous-mild | secondary | future | delta_from_previous | mild (mild) | yes | At mild, delta_from_previous is identical to delta_from_clean by construction. |
| F6-delta_from_previous-medium | secondary | future | delta_from_previous | medium (medium) | yes | Identical rows and labels to S5 at medium (not independent). |

## 13. Long-answer caveat

Frozen wording, reported beside 7B results:

> "Under the frozen exact-match protocol, most 7B failure events coincide with a transition to a 5+ token response."

Always reported: **7B: 15 / 19** C->W events have 5+ token destination (failure) responses;
**3B: 0 / 17**. By failure stage:

| model | failure stage | C->W events | with 5+ token failure response |
|---|---|---|---|
| 3B | mild | 2 | 0 |
| 3B | medium | 8 | 0 |
| 3B | severe | 7 | 0 |
| 7B | mild | 4 | 4 |
| 7B | medium | 8 | 7 |
| 7B | severe | 7 | 4 |

These events are not removed, not relabelled and not called formatting errors, and no semantic
target is constructed. The 4 short-answer 7B C->W events are insufficient for a separate
standalone performance estimate.

## 14. Threshold analysis (deferred)

Phase 2D starts threshold-free: AUROC/AUPRC are evaluated before any threshold-based warning
rule, and the first evaluator block calculates no threshold. No threshold is selected in this
protocol. Planned secondary work only:

- Primary candidate for raw signals: a model-specific correct-clean distribution quantile
  threshold. This is target-outcome-label-free but still conditioned on current exact-match
  correctness. Candidate quantiles (for example 0.90 or 0.95) must be frozen before use.
- Thresholds selected using target labels: nested leave-one-sample-group-out evaluation.
- Bootstrap-trained thresholds are not used as the primary method.

## 15. False-alarm definitions

- **One-step false alarm:** a warning at a currently-correct stage AND the next stage remains
  correct (C->C).
- **Future-target false alarm:** a warning at a currently-correct stage AND there is no later C->W
  in that trajectory.
- Later reports distinguish row-level and sample-cluster-level false alarms, because clean states
  are repeated across the four family trajectories of a sample.

## 16. Multiplicity and reporting

- Primary pre-specified family: 5 raw metrics x one-step target x 2 models = **10** model/metric
  estimates (plan entry P1).
- All five metrics are reported in the fixed order above; the metric with the most favourable
  result is never selected retrospectively for presentation.
- No p-value significance testing in the first Phase-2D block; point estimates and
  cluster-bootstrap uncertainty intervals are reported.
- All delta and future-target analyses are clearly labelled secondary.
- Known redundancy: for single-token answers, mean probability = min probability and mean
  entropy = max entropy. Agreement between these paired metrics is therefore not independent
  confirmation.

## 17. Known structural properties and limitations

- Clean-stage predictor values of a model/sample are repeated across its four family trajectories
  (tied scores whose labels may differ).
- Eligibility is conditioned on current exact-match correctness, which depends on ground truth.
- For the primary target each model has positives in only 9 sample clusters; intervals are
  expected to be wide.

## 18. Planned outputs (not created in this checkpoint)

Evaluator: `scripts/evaluate_3b_7b_early_warning.py`. Outputs in this directory:
`support_counts.csv`, `signal_performance.csv`, `cluster_bootstrap_intervals.csv`,
`bootstrap_validity.csv`, `cross_model_performance_differences.csv`,
`long_answer_composition.csv`, `PHASE2D_RESULTS.md`. CSV floats use Python `repr`; markdown
tables use 3 decimals. The evaluator must read this configuration, verify the input hashes and
structural supports above before computing anything, and provide a `--check` mode.

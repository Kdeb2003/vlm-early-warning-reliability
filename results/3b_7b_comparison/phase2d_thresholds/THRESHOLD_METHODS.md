# Phase 2D thresholds: raw clean-reference threshold protocol (pre-registered)

Methods version: `phase2d-thresholds-v1`. Machine-readable twin: `threshold_config.json` (same
directory). Frozen on branch `kushal-3b-7b-analysis` on top of `813296e4546cf39620003f92be4a707baf3bfc10` (Phase-2D threshold-free
results) **before any threshold value or threshold-performance value was calculated**. This is a
sensitivity analysis at two pre-specified operating points, not the selection of a warning rule.
The threshold-free Phase-2D results motivate the analysis but were not used to choose any element
of this protocol.

## 1. Provenance

- Phase-2D protocol commit: `67e77e93eb1fe80a8fa5010f0af9910cf9fcbd28`; Phase-2D results commit: `813296e4546cf39620003f92be4a707baf3bfc10`.
- Frozen bootstrap draw matrix: `numpy.random.Generator(numpy.random.PCG64(20260929)).integers(0, 20, size=(10000, 20))`,
  indexing the 20 `sample_group_key` values in sorted text order. Draw-matrix hash (SHA-256 of the
  little-endian int64 bytes, as recorded by the Phase-2D evaluator in `bootstrap_validity.csv`):
  `df1ef55900d80f4f011dfbb2c499e2ce67b1173f5a9a17364f468de0dd717754`. The threshold evaluator must regenerate this exact matrix.
- Pinned files (SHA-256 of LF bytes); the threshold evaluator must stop if any differs:

| group | file | SHA-256 |
|---|---|---|
| phase2c_inputs | `future_failure_opportunities.csv` | `31445c144420429dc5d978e405092d3237f04a2b826b3fcc1263bd98ddcc0f5d` |
| phase2c_inputs | `one_step_opportunities.csv` | `62e2d507d9f59c73b75ddd6d3ed3ac9910c8e17bce643dd0c5138ba681707696` |
| phase2c_inputs | `prefailure_events.csv` | `e437e25009e5fce39d3d69cb990d6de5267c368d6b2605c99019b8b3b1a04faa` |
| phase2c_inputs | `prefailure_stages.csv` | `5e1edcfc512c404e7f33cd5f509f5898f89a1a45c17082468ed02c086958a514` |
| phase2d_protocol | `PHASE2D_METHODS.md` | `b54314fcad9e0a32460eb3f869c69b0939a06741fc6145e3599f5455dee0db3f` |
| phase2d_protocol | `evaluation_config.json` | `96309abd5f500386c35389c2044e0ae15bb747c6c5d449004f2b15115f246427` |
| phase2d_results | `PHASE2D_RESULTS.md` | `92fb0cc0cc6ba84314f85eebcda5246f0ee9e3e7f93e9c660532adb2fff5a4eb` |
| phase2d_results | `bootstrap_validity.csv` | `1d05edbbf11130c7ba3b99dbefc4dc9a569c673c6d0a612f3ee8825f8506f32a` |
| phase2d_results | `cluster_bootstrap_intervals.csv` | `57ed57c38a071d485da9586de2be40c54b27010899eba28240176591ba97e9bf` |
| phase2d_results | `cross_model_performance_differences.csv` | `5ee7aaab0808fc4e6fdfd718e1a272c0df8580696b7e7d38ad50c447d865bb5b` |
| phase2d_results | `long_answer_composition.csv` | `51152f1998d15e20a2aa73342e0e3d54aca4f83b0c27f7a5faa334feb0f8a3e6` |
| phase2d_results | `signal_performance.csv` | `55134c8e1837869e8e9b55594c5bec0ea4977e1b42ef3af1dd5e99c2ae517f79` |
| phase2d_results | `stage_support.csv` | `052e42cb0f97ffff2764b02c23a42849b4ee8f6f2cb6e0d6e7ee88d385b5ee5c` |
| phase2d_evaluator | `scripts/evaluate_3b_7b_early_warning.py` | `086d1a4ef258d2c7c6821a2b0b9eeeaf25b67290944671166bdfa6436d5d5826` |

Correctness is the frozen exact-match protocol; no semantic relabeling of any kind.

## 2. Target and evaluation rows

Only `target_next_stage_failure` (`one_step_opportunities.csv`). Eligible rows: currently
exact-match-correct FROM stages of adjacent transitions. Positive = C->W; negative = C->C; W->W and
W->C excluded. Eligibility is unchanged from Phase 2D.

| model | n | positive | negative | eligible clusters | clean rows | mild + medium rows |
|---|---|---|---|---|---|---|
| 3B | 198 | 17 | 181 | 18 | 68 | 130 |
| 7B | 162 | 19 | 143 | 17 | 56 | 106 |

No future-failure target (`target_future_c_to_w`) threshold analysis in this block.

## 3. Signals and risk orientation

Only the five raw current-stage metrics, in the frozen order. No delta from clean, no delta from
previous, no semantic features and no answer-length features. Risk orientation is the frozen Phase-2D
raw orientation (higher risk score = greater hypothesized failure risk); it is not altered by any
threshold result.

| metric | source column | risk score |
|---|---|---|
| `mean_generated_token_probability` | `pred_mean_generated_token_probability` | -value |
| `min_generated_token_probability` | `pred_min_generated_token_probability` | -value |
| `mean_predictive_entropy` | `pred_mean_predictive_entropy` | +value |
| `max_predictive_entropy` | `pred_max_predictive_entropy` | +value |
| `mean_token_nll` | `pred_mean_token_nll` | +value |

## 4. Clean reference population

The threshold for a model and metric is estimated from the model's **unique clean exact-match-correct
model/sample observations**, using their risk-oriented raw scores. Each clean condition appears as four
identical family copies (blur, dark, noise, jpeg) in the trajectory and opportunity tables; verified
before de-duplication that all four copies agree on correctness, normalized answer, answer token count
and all five metrics. Each model/sample contributes exactly once. Within each model and metric the
reference values are all distinct (no ties). Thresholds are model-specific and never pooled. No target
label is used to choose any threshold; the reference is conditioned only on current (clean)
exact-match correctness.

Reference n: **3B = 17**, **7B = 14**. Frozen reference keys:

| model | # | sample_group_key |
|---|---|---|
| 3B | 1 | `2327964/17195070` |
| 3B | 2 | `2332903/06318632` |
| 3B | 3 | `2334989/11156376` |
| 3B | 4 | `2342823/12947933` |
| 3B | 5 | `2349790/06838033` |
| 3B | 6 | `2352009/05925312` |
| 3B | 7 | `2352191/13664499` |
| 3B | 8 | `2353402/0121906` |
| 3B | 9 | `2353910/08771781` |
| 3B | 10 | `2370567/16246462` |
| 3B | 11 | `2372563/14618469` |
| 3B | 12 | `2372873/0689015` |
| 3B | 13 | `2384946/19834121` |
| 3B | 14 | `2400861/08223880` |
| 3B | 15 | `2401001/14289605` |
| 3B | 16 | `2406719/07490126` |
| 3B | 17 | `2410522/05831963` |
| 7B | 1 | `2327964/17195070` |
| 7B | 2 | `2332903/06318632` |
| 7B | 3 | `2334989/11156376` |
| 7B | 4 | `2340293/01575935` |
| 7B | 5 | `2342823/12947933` |
| 7B | 6 | `2349790/06838033` |
| 7B | 7 | `2352009/05925312` |
| 7B | 8 | `2353402/0121906` |
| 7B | 9 | `2353910/08771781` |
| 7B | 10 | `2372563/14618469` |
| 7B | 11 | `2372873/0689015` |
| 7B | 12 | `2400861/08223880` |
| 7B | 13 | `2401001/14289605` |
| 7B | 14 | `2406719/07490126` |

Some evaluation clusters have no clean-correct reference because their clean stage is exact-match
incorrect and they become currently correct only after a W->C recovery: 3B
`2340293/01575935`; 7B `2352191/13664499`, `2370567/16246462`, `2410522/05831963`. Their rows are
evaluated; they contribute nothing to the reference.

## 5. Operating points and quantile method

Exactly two quantiles: **q90 = 0.90** and **q95 = 0.95**; no other quantile may be added. Each
model x metric x quantile is one operating point: 2 x 5 x 2 = **20** operating points, always reported
in this fixed order (model; metric in frozen order; q90 before q95). No operating point is designated
as preferred.

| order | model | metric | quantile |
|---|---|---|---|
| 1 | 3B | `mean_generated_token_probability` | q90 |
| 2 | 3B | `mean_generated_token_probability` | q95 |
| 3 | 3B | `min_generated_token_probability` | q90 |
| 4 | 3B | `min_generated_token_probability` | q95 |
| 5 | 3B | `mean_predictive_entropy` | q90 |
| 6 | 3B | `mean_predictive_entropy` | q95 |
| 7 | 3B | `max_predictive_entropy` | q90 |
| 8 | 3B | `max_predictive_entropy` | q95 |
| 9 | 3B | `mean_token_nll` | q90 |
| 10 | 3B | `mean_token_nll` | q95 |
| 11 | 7B | `mean_generated_token_probability` | q90 |
| 12 | 7B | `mean_generated_token_probability` | q95 |
| 13 | 7B | `min_generated_token_probability` | q90 |
| 14 | 7B | `min_generated_token_probability` | q95 |
| 15 | 7B | `mean_predictive_entropy` | q90 |
| 16 | 7B | `mean_predictive_entropy` | q95 |
| 17 | 7B | `max_predictive_entropy` | q90 |
| 18 | 7B | `max_predictive_entropy` | q95 |
| 19 | 7B | `mean_token_nll` | q90 |
| 20 | 7B | `mean_token_nll` | q95 |

Quantile computation (frozen):

```
numpy.quantile(np.asarray(reference_scores, dtype=np.float64), [0.90, 0.95], method="linear")
```

This is Hyndman-Fan type 7. Equivalent order-statistic formula on the sorted risk-oriented scores
x[0] <= ... <= x[n-1]:

```
h = (n - 1) * q
j = floor(h)
threshold = x[j] + (h - j) * (x[j+1] - x[j])
```

The threshold evaluator must reproduce the NumPy result independently from this formula.

## 6. Warning operator and false alarm

`warning = risk_score > threshold` (**strictly greater than**). `risk_score == threshold` is not a
warning; later outputs count the rows exactly equal to the threshold. No `>=` variant may be evaluated
after results are seen.

Row-level false alarm (frozen): warning = True AND `target_next_stage_failure` = False, i.e. a warning
on a C->C row.

## 7. Small-reference limitation (structural, not a performance result)

| model | reference n | quantile | h | j | weight on x[j+1] | x[j] | x[j+1] | full-reference exceedance under > |
|---|---|---|---|---|---|---|---|---|
| 3B | 17 | q90 | 14.4 | 14 | 0.4 | x[14] = rank 3 from the top | x[15] = rank 2 from the top | 2/17 |
| 3B | 17 | q95 | 15.2 | 15 | 0.2 | x[15] = rank 2 from the top | x[16] = rank 1 from the top | 1/17 |
| 7B | 14 | q90 | 11.7 | 11 | 0.7 | x[11] = rank 3 from the top | x[12] = rank 2 from the top | 2/14 |
| 7B | 14 | q95 | 12.35 | 12 | 0.35 | x[12] = rank 2 from the top | x[13] = rank 1 from the top | 1/14 |

For both models q90 lies between the third- and second-largest reference values and q95 lies between
the second-largest value and the maximum. **q95 is highly sensitive to the upper extreme clean-reference
values.** Because the reference values are distinct and the interpolation weight is strictly between 0
and 1, exactly n - 1 - j references exceed each threshold: 3B q90 2/17, q95 1/17; 7B q90 2/14, q95
1/14. Nominal q90/q95 therefore do not imply exactly 10%/5% clean exceedance in these small samples,
and the same nominal quantile yields different actual exceedance rates in the two models. These are
structural reference facts that follow from n and q, not threshold-performance results.

## 8. In-sample clean caveat

The clean observations used to estimate each threshold also appear among the one-step clean
evaluation rows (each four times, once per family). This is not target-label leakage, but clean-stage
warning behaviour is partly determined by the reference construction. Future results must therefore
report descriptive confusion counts separately by stage (clean, mild, medium). The corrupted mild +
medium evaluation rows are the portion not used to construct the clean reference threshold.

## 9. Row-level metrics

For each of the 20 operating points, later outputs report: threshold, reference_n, interpolation h,
interpolation j, interpolation weight, reference exceedance count, n, positives, negatives, warnings,
TP, FP, TN, FN, rows_equal_threshold, recall / sensitivity, precision / PPV, specificity,
false_positive_rate, false_negative_rate, warning_rate and prevalence.

- recall = TP / (TP + FN)
- precision = TP / (TP + FP); **undefined when there are zero warnings, never encoded as 0**
- specificity = TN / (TN + FP)
- FPR = FP / (FP + TN)
- FNR = FN / (TP + FN)
- warning_rate = (TP + FP) / n
- prevalence = (TP + FN) / n

No F1, Youden index, combined score or optimised score is computed.

## 10. Stage descriptive counts

`threshold_stage_counts.csv`: for each model, metric, quantile and stage (clean, mild, medium): n,
positives, negatives, warnings, TP, FP, TN, FN. Descriptive counts only, no intervals; the thresholds
are the model-level thresholds (no stage-specific threshold selection).

## 11. Cluster-level alarm summary

`cluster_alarm_summary.csv`: for each model, metric, quantile and `sample_group_key` with eligible rows:
row_count, warning_row_count, any_warning, c_to_w_row_count, any_c_to_w, warnings_on_c_to_w_rows,
warnings_on_c_to_c_rows; plus, per model/metric/quantile, the 2x2 count of clusters (any warning x any
C->W). This is **co-occurrence only** (a warning and a C->W need not be in the same row). No cluster
precision or cluster recall is defined. Cluster-level summaries complement and never replace the
row-level metrics.

## 12. Bootstrap

The exact frozen Phase-2D draw matrix is reused (hash in Section 1); no new matrix is generated.
Threshold-bootstrap rule: **re-estimate the clean-reference threshold inside every replicate**
(`reestimate_per_replicate`):

1. take the replicate's 20 drawn original sample clusters (one row of the frozen matrix);
2. retain every eligible evaluation row of each drawn cluster;
3. construct the replicate clean-correct reference from the drawn clusters that have a clean-correct
   reference;
4. a cluster drawn k times contributes its clean reference and its evaluation rows k times;
5. recompute q90/q95 from the replicate reference with the same linear quantile rule;
6. apply that replicate-specific threshold, with the strict > rule, to that replicate's evaluation
   rows.

The full-data threshold is never used inside a replicate. The intervals therefore reflect both the
uncertainty of the reference-threshold estimate and the sampling of evaluation rows. Point estimates
use the full-data thresholds on the full observed rows. Bootstrap statistics: threshold, recall,
precision, specificity, FPR, FNR, warning rate. Duplicated reference draws can create ties at a
replicate threshold; the strict > rule applies unchanged.

Validity (per statistic and replicate):

- every statistic, including the threshold: at least **5** clean-reference draws;
- recall / FNR: at least 1 positive row;
- specificity / FPR: at least 1 negative row;
- precision: at least 1 warning;
- warning rate: at least 1 evaluation row.

Valid replicates, invalid replicates and the valid fraction are recorded for every statistic. Minimum
valid fraction **0.95**; below it the interval is reported as "not estimable". Intervals: 95% percentile
(2.5th and 97.5th percentiles, linear interpolation) over valid replicates. With 20 clusters,
percentile intervals may have less than nominal coverage.

## 13. 7B long-answer caveat

Frozen sentence, reported beside every 7B threshold result:

> "Under the frozen exact-match protocol, most 7B failure events coincide with a transition to a 5+ token response."

7B: 15 / 19 C->W events end in 5+ token destination answers; 3B: 0 / 17. No events are removed, no
labels are changed, and no short-answer-only threshold estimate is produced. The 7B clean references
are clean-correct (short-answer) states, whereas most 7B failures are transitions to long responses.

## 14. Cross-model interpretation

3B and 7B are shown side by side only; no paired threshold-performance difference intervals are
computed and the models are not ranked. Direct comparison is limited because (1) the eligible
evaluation rows differ; (2) prevalence differs; (3) clean-reference n and content differ; (4) the same
nominal quantile yields different actual clean exceedance rates; (5) failure composition differs; (6)
positive counts are small.

## 15. Exclusions

- No delta thresholds (delta from clean is 0 and delta from previous is empty at clean, so no clean
  reference exists). Any later delta threshold analysis requires a separately frozen nested
  leave-one-sample-group-out method; no delta threshold may be selected and evaluated on the same rows.
- No future-failure target thresholds.
- No optimisation of any threshold against target labels; no label-selected threshold.

## 16. Planned outputs and evaluator gates (not created in this checkpoint)

Evaluator: `scripts/evaluate_3b_7b_threshold_rules.py`. Outputs in this directory:
`clean_reference_support.csv`, `threshold_values.csv`, `threshold_performance.csv`,
`threshold_stage_counts.csv`, `cluster_alarm_summary.csv`, `threshold_bootstrap_intervals.csv`,
`THRESHOLD_RESULTS.md`. No figures. The evaluator must stop unless: pinned hashes match; this protocol
is unchanged and agrees with its config; raw signals and the one-step target only; reference keys and
n (17 / 14) re-derived with identical family copies; model-specific thresholds; exactly q90/q95; the
linear quantile reproduced by the order-statistic formula; strict >; thresholds computed without
labels; row-level confusion counts, stage counts and cluster summaries reconcile; precision undefined
(not 0) with zero warnings; the frozen draw matrix reproduced by hash; thresholds re-estimated per
replicate with validity counts; the 7B caveat present; no ranking wording; `--check` reproduces every
output byte-identically.

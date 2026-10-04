# RQ2 protocol: static difficulty versus degradation-related change (Checkpoint 17B, pre-specified)

Status: analysis protocol, frozen **before** any of the analyses defined here is executed.
Methods version: `rq2-difficulty-degradation-v1`.
Branch: `kushal-rq2-difficulty-degradation`, created from `origin/kushal-research-freeze`
(`ecf577b54286abdc6446b382426d26c1e9971ffd`). Analysis inputs are read from
`origin/kushal-3b-7b-analysis` (`ee576befce6186cf3b4a6ab2ad9a11824d3ba9c6`).

Governing documents (authoritative):
- [`RESEARCH_QUESTIONS_AND_ESTIMANDS.md`](RESEARCH_QUESTIONS_AND_ESTIMANDS.md): RQ2 is defined in
  section 5.
- [`INTERPRETATION_BOUNDARIES.md`](INTERPRETATION_BOUNDARIES.md): section 5 (open issue) and
  section 10 (terminology).

This document contains no new scientific result. Where it quotes numbers, they are existing
structural supports or existing Phase-2D results, each cited.

## 1. Question and scope

**RQ2.** Does within-sample change in uncertainty under corruption carry information about
next-stage failure beyond the uncertainty, or sample difficulty, already visible at the clean
baseline of the same sample?

The existing evidence cannot decide between four possibilities (`INTERPRETATION_BOUNDARIES.md`
section 5):
- (A) static sample difficulty;
- (B) degradation-related within-sample change;
- (C) both;
- (D) evidence too uncertain to distinguish them.

This protocol defines transparent same-row, paired and within-sample statistics that separate
these possibilities as far as the 20-sample pilot allows.

**Scope:**
- Qwen2.5-VL-3B only.
- Frozen one-step target only.
- The five frozen uncertainty metrics only.

7B is excluded because its current exact-match target is response-format sensitive
(`INTERPRETATION_BOUNDARIES.md` sections 2-4). An analogous 7B analysis requires a later, separately
frozen protocol after the 7B target issue has been addressed.

## 2. Inputs (read-only; the future evaluator must stop on any hash mismatch)

All from `origin/kushal-3b-7b-analysis` at `ee576befce6186cf3b4a6ab2ad9a11824d3ba9c6`. SHA-256 is
over LF bytes, as recorded in the cited validation files.

| file | role | SHA-256 | recorded in |
|---|---|---|---|
| `results/3b_7b_comparison/phase2c_prefailure/one_step_opportunities.csv` | rows, labels, R_current, delta-from-clean | `62e2d507d9f59c73b75ddd6d3ed3ac9910c8e17bce643dd0c5138ba681707696` | `PHASE2C_VALIDATION.md` |
| `results/3b_7b_comparison/trajectories/trajectory_long.csv` | clean-stage metric values (R_clean) | `fcb64c5e7f5e1ab7f120f53860d4d883fc4a1a6b686b385c1b712e63e439c227` | `TRAJECTORY_VALIDATION.md` |
| `results/3b_7b_comparison/phase2d_warning/signal_performance.csv` | reproduction gate only (section 9) | `55134c8e1837869e8e9b55594c5bec0ea4977e1b42ef3af1dd5e99c2ae517f79` | `THRESHOLD_METHODS.md` section 1 |
| `results/3b_7b_comparison/phase2d_warning/cluster_bootstrap_intervals.csv` | reproduction gate only (section 9) | `57ed57c38a071d485da9586de2be40c54b27010899eba28240176591ba97e9bf` | `THRESHOLD_METHODS.md` section 1 |

- Identifiers are read as strings, keeping leading zeros in `question_id`.
- Correctness and labels are the frozen exact-match labels. They are used unchanged; no row is
  relabelled.

## 3. Primary RQ2 population

Rows of `one_step_opportunities.csv` with:
- `ctx_model == "3b"`;
- `ctx_current_stage` in {`mild`, `medium`}.

Within the one-step table, these are exactly the currently exact-match-correct mild/medium FROM
stages with an adjacent next stage:
- `target_next_stage_failure == True` corresponds to C->W;
- `False` corresponds to C->C (`PHASE2C_VALIDATION.md` "Definitions").

The population is identical to the existing Phase-2D `delta_eligible` population for 3B
(`PHASE2D_METHODS.md` section 11). Its frozen structural support is 130 rows, 15 positive, 115
negative, 18 eligible sample clusters and 9 positive sample clusters. The evaluator must re-derive
these counts and stop if they differ.

Exclusions and non-exclusions:
- **Clean current stages are excluded.** Within-sample change from clean is 0 there by construction.
- **Severe is never a FROM stage.**
- **Nothing else is removed.** No family, sample, post-recovery row or unusual answer is dropped.
  Rows in samples whose clean stage is exact-match incorrect (post-recovery states) remain in the
  primary population. Their treatment belongs to a later, separately frozen sensitivity protocol.
- **Every primary predictor comparison** (Analyses A, B, C, D, F) uses exactly this row set. Analysis
  E uses the informative-sample subset of it (section 8).

## 4. Metrics, risk orientation and predictor definitions

Metrics, in the fixed Phase-2D order:
1. `mean_generated_token_probability`
2. `min_generated_token_probability`
3. `mean_predictive_entropy`
4. `max_predictive_entropy`
5. `mean_token_nll`

Constraints:
- No token-diagnostic feature (margins, top-k quantities, raw/processed variants) is used.
- Risk orientation is the frozen Phase-2D orientation (`PHASE2D_METHODS.md` section 5): sign
  `s_m = -1` for the two probability metrics and `s_m = +1` for the other three. A higher risk score
  means greater hypothesized failure risk.

Predictor definitions, for eligible row `i` (sample `g`, family `f`, current stage `t`) and metric
`m`:

| predictor | definition | source |
|---|---|---|
| `R_current[i,m]` | `s_m * pred_{m}[i]` | `one_step_opportunities.csv` (identical to the Phase-2D raw score) |
| `R_clean[i,m]` | `s_m * x_clean[g,m]`, where `x_clean[g,m]` is the stored value of metric `m` in the 3B clean-stage row (`stage == "clean"`) of `trajectory_long.csv` for sample `g` | `trajectory_long.csv` |
| `Delta_clean[i,m]` | `s_m * pred_{m}_delta_from_clean[i]` | `one_step_opportunities.csv` (identical to the Phase-2D `delta_from_clean` score) |

Details of the definitions:

- **R_clean ignores clean correctness.** It is taken from the clean condition regardless of whether
  that clean answer is correct. For a post-recovery row whose sample is wrong at clean, R_clean is
  the uncertainty of that incorrect clean answer.
- **The clean value is the same in every family.** The four family copies of a sample's clean row
  are identical (`TRAJECTORY_VALIDATION.md` "Clean-baseline reuse"). The evaluator must verify this
  equality and read any one copy.
- **R_clean is not reconstructed by subtraction.** It is never computed as
  `pred_{m} - pred_{m}_delta_from_clean`.

Identity with the existing delta convention:
- **How the stored delta was built.** Phase 2C wrote `pred_{m}_delta_from_clean = cur[m] - clean[m]`
  as literal float subtraction (`scripts/build_3b_7b_prefailure_context.py`, function computing
  `pred_` values). Phase 2A requires `delta_{m}_from_clean == m - clean[m]`
  (`scripts/build_3b_7b_trajectories.py`).
- **Why this equals R_current - R_clean.** IEEE-754 negation is exact, so
  `s_m * (a - b) == (s_m * a) - (s_m * b)` exactly. Therefore
  `Delta_clean = R_current - R_clean` holds exactly.
- **Gate.** The evaluator must verify `Delta_clean[i,m] == R_current[i,m] - R_clean[i,m]` (exact
  float equality) for all 130 x 5 cells and stop otherwise. No alternative delta convention is
  introduced.

**Stage-only predictor (Analysis F):** `stage_score[i] = ctx_current_severity_index[i]`, with
mild = 1 and medium = 2. A higher value means a later stage.

**Known redundancy:** for single-token answers, mean probability = min probability and mean entropy
= max entropy (`PHASE2D_METHODS.md` section 16). Agreement between those metric pairs is not
independent confirmation.

## 5. Statistics

- **AUROC:** the Mann-Whitney probability that a random positive row has a higher score than a
  random negative row, with ties counted as 0.5. Computed exactly as `auroc_auprc` in
  `scripts/evaluate_3b_7b_early_warning.py`, with cluster multiplicities used as row weights.
- **AUPRC:** average precision with tied scores grouped (same function), always shown with
  prevalence = positives / n.
- **Ties are expected.** All rows of one sample share one R_clean value (Analysis A), and the stage
  score takes only two values (Analysis F). Ties are handled by the midrank / grouped-threshold rules
  above. Nothing is jittered or broken.

## 6. Analyses

### Analysis A: static-difficulty baseline (R_clean)

- **Statistic:** AUROC and AUPRC of `R_clean` for `target_next_stage_failure` on the primary rows,
  for each of the five metrics.
- **Purpose:** asks whether next-stage failure on these rows can already be discriminated by the
  sample's clean uncertainty alone.
- **Interpretation:** a clean-only signal above chance is evidence that **static sample difficulty**
  contributes to the apparent warning signal. It is not evidence of degradation tracking.
- **Dependence:** repeated rows of one sample legitimately share R_clean. They are not independent;
  intervals come from the cluster bootstrap only.

### Analysis B: current-stage signal (R_current)

- **Statistic:** AUROC and AUPRC of `R_current` on the same rows.
- **Relation to existing results:** this reproduces the existing Phase-2D same-row raw comparator
  (plan entry S4, 3B). It is reported only as the comparison partner for A and D, not as a new
  result.

### Analysis C: within-sample change signal (Delta_clean)

- **Statistic:** AUROC and AUPRC of `Delta_clean` on the same rows. A higher Delta_clean means
  movement in the hypothesized risk direction relative to the sample's own clean baseline.
- **Relation to existing results:** this reproduces the existing Phase-2D delta-from-clean analysis
  (plan entry S2, 3B).
- **Interpretation:** discrimination by Delta_clean is evidence that change relative to the sample's
  own clean baseline is *associated* with impending failure. On its own it is not described as causal
  degradation tracking.

### Analysis D: paired current-versus-clean comparison (key corrective statistic)

For each metric:
- `Delta_AUROC_current_vs_clean = AUROC(R_current) - AUROC(R_clean)` (primary within D);
- `Delta_AUPRC_current_vs_clean = AUPRC(R_current) - AUPRC(R_clean)` (secondary).

Both are computed on the identical rows, so prevalence is identical and the comparison is paired.

In every bootstrap replicate both AUROCs are computed on the **same** replicate weights and then
subtracted inside that replicate. Confidence-interval endpoints are never subtracted.

Interpretation:
- A positive difference means current-stage information ranks impending failures above
  non-failures more often than static clean difficulty does.
- An interval that includes 0 means the pilot does not clearly establish incremental
  discrimination.

### Analysis E: within-sample concordance (removes between-sample difficulty)

See section 8.

### Analysis F: stage-only baseline

- **Statistic:** AUROC and AUPRC of `stage_score` (mild = 1, medium = 2) on the same rows.
- **Model:** none fitted. Family identity is not used as a predictor.
- **Purpose:** checks whether the pooled discrimination could be explained merely by being later
  in the corruption sequence.
- **Context:** per-family and per-stage support (rows, positives, negatives) is reported
  descriptively in the support table.

### No multivariate model

No logistic regression (including clean + delta), random forest, SVM, neural network, learned
warning model, multi-covariate regression or feature-selection procedure is fitted. With 18 eligible
and 9 positive sample clusters, RQ2 is answered only with the transparent paired and within-sample
statistics above.

## 7. Cluster bootstrap

Reuses the frozen Phase-2D machinery and draw matrix (`PHASE2D_METHODS.md` section 8):

- **Clustering unit:** `sample_group_key = image_id/question_id`. The universe is the 20 original
  samples in sorted text order (`PHASE2D_METHODS.md` section 2), including the two samples with no
  eligible 3B rows.
- **Draw matrix:**
  `numpy.random.Generator(numpy.random.PCG64(20260929)).integers(0, 20, size=(10000, 20))`. B =
  10000. The matrix SHA-256 (little-endian int64) must equal
  `df1ef55900d80f4f011dfbb2c499e2ce67b1173f5a9a17364f468de0dd717754`. No new matrix is generated.
- **Replicate weights:** in replicate `r`, cluster `g` has multiplicity `k_rg` (the number of times
  it is drawn). All eligible rows of a selected cluster travel together, and a cluster drawn `k`
  times contributes its rows `k` times (row weight `k_rg`). Rows are never resampled individually.
  Clusters without eligible rows contribute nothing but remain in the universe.
- **One draw for everything:** the same draw matrix and the same replicate weights are used for
  every metric, every predictor (R_clean, R_current, Delta_clean, stage) and every analysis.
- **Validity:**
  - an AUROC/AUPRC replicate is invalid if positive or negative weight is zero;
  - a paired difference (D) is valid only if both component statistics are valid in that replicate
    (on identical rows the validity is identical);
  - invalid replicates are counted and reported for every estimate.
- **Intervals:** 95% percentile intervals (2.5th and 97.5th percentiles, `numpy.percentile`,
  `method="linear"`) over valid replicates. If valid replicates / 10000 < 0.95 the interval is
  reported as "not estimable" (existing project convention, `interval()` in
  `scripts/evaluate_3b_7b_early_warning.py`). Point estimates use the full observed data with unit
  weights.
- **Coverage caveat:** with 20 clusters (9 positive), percentile intervals may under-cover. They are
  descriptive uncertainty statements, not tests.

## 8. Analysis E: within-sample concordance (definition and bootstrap)

**Informative sample.** A 3B `sample_group_key` `g` is informative if, within the primary row
population, it has at least one positive (C->W) row and at least one negative (C->C) row. Rows may
come from any family and from mild or medium. Informativeness is a property of the observed data
and is fixed before resampling.

**Per-sample concordance.** For an informative sample `g` with positive rows `P_g`, negative rows
`N_g` and predictor `X`:

```
c_g(X) = [ #{(p, q) in P_g x N_g : X_p > X_q} + 0.5 * #{(p, q) in P_g x N_g : X_p == X_q} ] / (|P_g| * |N_g|)
```

Predictors:
- `X = R_current` and `X = Delta_clean`, for each of the five metrics.
- `R_clean` is not used, because it is constant within a sample and every within-sample pair would
  tie (concordance identically 0.5).

**Structural identity (stated before execution).** Within one sample R_clean is constant and
`Delta_clean = R_current - R_clean`, so Delta_clean is a monotone non-decreasing transformation of
R_current within that sample. Consequently `c_g(R_current)` and `c_g(Delta_clean)` are
mathematically identical, except where floating-point subtraction of the common clean value turns a
strict inequality into a tie. Both values are reported as requested, but they are **not**
independent evidence.

Required gate and report:
- The evaluator must report, per sample and metric, whether the two concordances are exactly equal.
- If they are not, it must report the number of affected pairs. No adjustment is made.
- Analysis E therefore provides a single within-sample answer per metric: whether, inside the same
  image/question, rows immediately preceding failure carry higher current risk (equivalently, larger
  change from clean) than rows that stay correct.

**Primary summary: macro average.** `MC(X) = mean over informative samples of c_g(X)`. Each
informative sample has equal weight regardless of its number of rows or pairs.

**Support rule.** Let `n_inf` be the number of informative samples.
- `n_inf = 0`: MC is not estimable.
- `n_inf` = 1 to 3: the observed MC point estimate is reported descriptively, together with every
  individual `c_g` and the support counts. No bootstrap interval is reported for MC, and Analysis E
  may not support Pattern B or C (section 11).
- `n_inf >= 4`: the MC point estimate and its pre-specified bootstrap interval are reported, and
  Analysis E may contribute to the interpretation framework.

The `>= 4` rule is a conservative support rule carried over from the Phase-2D small-cluster
convention (`PHASE2D_METHODS.md` section 10). It is not a statistical significance threshold.

**Bootstrap (same draw matrix):**
- Per-sample concordances `c_g` are fixed by the observed data; duplicating a cluster duplicates
  both its positive and negative rows and leaves `c_g` unchanged.
- No pair is ever formed across different samples, or across copies of a sample.
- In replicate `r`: `MC_r(X) = sum_g k_rg * c_g(X) / sum_g k_rg`, with the sums over informative
  samples. This keeps equal weighting per drawn sample instance.
- A replicate is invalid if `sum_g k_rg = 0`, i.e. no informative sample was drawn. Invalid
  replicates are counted, and nothing is imputed.
- Intervals and the 0.95 valid-fraction rule are as in section 7.

**Reference value.** 0.5 is the no-within-sample-ordering value. Interval location relative to 0.5
is described ("entirely above / includes / entirely below"), never tested.

**Limitation stated in advance.** Within-sample pairs can span different families and different
stages of the same sample. Between-sample difficulty is held constant, but family and stage are not.
The sample-level table therefore also reports, per informative sample:
- the number of pairs whose two rows share a family;
- the number of pairs whose two rows share a stage.

These counts are descriptive only.

Analysis E is a corrective, exploratory analysis because its support is very small (at most the 9
positive clusters can be informative).

## 9. Validation gates for the future evaluator (all must pass before any output is written)

1. **Inputs:** input hashes (section 2) and draw-matrix hash (section 7) match.
2. **Support:** the primary population re-derives as 130 / 15 / 115 rows, 18 eligible clusters and
   9 positive clusters.
3. **Clean values:** the four family copies of every 3B clean row agree on all five metrics, and
   every primary row finds exactly one clean value.
4. **Delta identity:** `Delta_clean == R_current - R_clean` exactly for every row and metric
   (section 4).
5. **Reproduction:**
   - Analysis B point estimates and intervals must equal the existing 3B S4 entries;
   - Analysis C point estimates and intervals must equal the existing 3B S2 entries;
   - both against `signal_performance.csv` and `cluster_bootstrap_intervals.csv`.

   Any mismatch stops the run. It would mean the population or orientation differs from the frozen
   Phase-2D definitions.
6. **Independent recomputation:** every point estimate is recomputed by an independent pairwise
   Mann-Whitney / threshold-loop path. Every per-sample concordance is recomputed by explicit pair
   enumeration. Paired differences are recomputed from per-replicate component values for a subset
   of replicates, by literal row duplication.
7. **Labels unchanged:** no label, row or metric value differs from the inputs.
8. **No forbidden content:** no model is fitted, no token-diagnostic file is read, and no p-value or
   significance wording appears.
9. **Determinism:** a `--check` mode regenerates every output byte-identically.

## 10. Pre-specified reporting matrix

Planned evaluator: `scripts/evaluate_rq2_difficulty_degradation.py`. Planned outputs:
`results/rq2_difficulty_degradation/`. Metrics always appear in the fixed order, and all five are
always reported. No metric, predictor or table is selected for emphasis after results are seen.

**Support tables**
- `rq2_support.csv`, one row per 3B `sample_group_key` of the 20-sample universe:
  - positive rows; negative rows; mild rows; medium rows;
  - rows per family;
  - `informative_for_within_sample` (True/False);
  - within-sample pair count;
  - pairs sharing a family; pairs sharing a stage.
- A family x stage summary of rows, positives and negatives (descriptive).

**TABLE RQ2-A: static vs current vs change** (`rq2_signal_performance.csv`). One row per metric:
- `metric`, `n`, `positive`, `negative`, `clusters`, `positive_clusters`, `prevalence`;
- `clean_AUROC` [95% CI], `current_AUROC` [95% CI], `delta_AUROC` [95% CI] (the AUROC of
  Delta_clean, Analysis C);
- `clean_AUPRC` [95% CI], `current_AUPRC` [95% CI], `delta_AUPRC` [95% CI] (Analysis C);
- valid and invalid replicates per statistic.

**TABLE RQ2-B: incremental comparison** (`rq2_paired_differences.csv`). One row per metric:
- `current_minus_clean_AUROC` [95% CI];
- `current_minus_clean_AUPRC` [95% CI];
- `valid_bootstrap`, `invalid_bootstrap`.

**TABLE RQ2-C: within-sample concordance** (`rq2_within_sample_concordance.csv`). One row per
metric x predictor_type (`R_current`, `Delta_clean`):
- `informative_samples`, `macro_concordance` [95% CI; the interval is reported only when
  `informative_samples >= 4`; with 1-3 the point estimate alone is labelled "descriptive, no
  interval (support rule)"; with 0 the cell reads "not estimable"];
- `valid_bootstrap`, `invalid_bootstrap`;
- `identical_to_other_predictor` (True/False) and the number of float-tie-affected pairs.

A companion file, `rq2_within_sample_sample_level.csv`, holds one row per informative sample x
metric x predictor: positive rows, negative rows, pairs and `c_g`.

**TABLE RQ2-D: stage-only baseline** (`rq2_stage_baseline.csv`):
- n, positive, negative, prevalence;
- AUROC [95% CI], AUPRC [95% CI];
- valid and invalid replicates.

**Report** (`RQ2_RESULTS.md`): all tables above; the interpretation section of section 11; the
non-independence statement of section 12; the terminology of `INTERPRETATION_BOUNDARIES.md`
section 10.

## 11. Pre-specified interpretation framework

**Reference values.** Interpretation is descriptive interval location only: whether the 95%
interval lies entirely above, includes or lies entirely below the reference value.
- AUROC: 0.5.
- Macro within-sample concordance: 0.5.
- Paired AUROC and AUPRC differences: 0.

Point estimates are reported as effect sizes.

**AUPRC is secondary descriptive evidence.** AUPRC and its bootstrap interval are always reported,
with the observed prevalence beside it. An AUPRC interval is never classified as above, including or
below prevalence, and AUPRC-versus-prevalence location is never used to assign Patterns A-D. The
reason is that bootstrap replicates can have different prevalence, because whole sample clusters are
resampled.

There is no p-value, no "significant" wording and no numeric success threshold.

**Patterns A-D are pre-specified interpretive archetypes, not an automatic classification
algorithm.**
- Results are first reported metric by metric, all five metrics in the fixed order.
- A pattern label may be used only when the evidence is qualitatively coherent across multiple
  metrics. The statement must acknowledge the frozen metric-redundancy caveat (section 4): agreement
  between mean and min probability, or between mean and max entropy, is not independent
  confirmation.
- No metric-count rule (for example "3 of 5 metrics") is used.
- No single metric may determine the global pattern label.
- If the metrics materially disagree, the disagreement is reported explicitly and Pattern D
  (inconclusive) is used. The favourable metrics are not selected.

Evidence components:
- **E1 (static difficulty):** Analysis A, R_clean AUROC.
- **E2 (incremental current-over-clean):** Analysis D, paired Delta_AUROC.
- **E3 (change signal):** Analysis C, Delta_clean AUROC.
- **E4 (within-sample ordering):** Analysis E, macro concordance.
- **Context:** Analysis F (stage-only) and Analysis B.

| pattern | evidence configuration (descriptive) | interpretation wording |
|---|---|---|
| **A. Predominantly static difficulty** | coherently across metrics, E1 AUROC intervals lie entirely above 0.5; E2 intervals include 0; E3 and E4 weak or uncertain (intervals include 0.5, or E4 not interval-estimable) | "the apparent next-stage discrimination may largely reflect pre-existing sample difficulty visible at clean" |
| **B. Within-sample stage-varying information** | coherently across metrics: E3 AUROC intervals lie entirely above 0.5 AND/OR E2 intervals lie entirely above 0 AND/OR E4 intervals lie entirely above 0.5 (E4 only when `n_inf >= 4`) | "within this pilot, within-sample stage-varying information under corruption contributes to next-stage failure discrimination beyond static clean difficulty" |
| **C. Mixed** | coherently across metrics, E1 shows discrimination AND at least one of E2/E3/E4 (E4 only when `n_inf >= 4`) also shows within-sample or incremental evidence | "both static clean difficulty and within-sample stage-varying information under corruption contribute" |
| **D. Inconclusive** | intervals broad and spanning the reference for the deciding components; valid fraction < 0.95; or metrics materially disagree | "the pilot does not distinguish static difficulty from within-sample stage-varying information" |

**Mechanistic scope of B and C.** Pattern B or C evidence is *consistent with*
degradation-related warning information. It does not by itself isolate corruption as a causal
mechanism, because within-sample comparisons can still differ in corruption family and stage
(section 8).

Further rules:
- **Overlap of A and B.** Where E1 shows discrimination, B-type evidence is reported as Pattern C,
  not B.
- **Choosing D.** If the evidence fits no row cleanly, D is reported. No pattern is forced.
- **Stage-only context.** If Analysis F shows discrimination comparable to B (current stage), the
  report must say that position in the corruption sequence alone carries comparable ranking
  information. Any Pattern B/C statement is then qualified accordingly.
- **Wording in every case:** "associated with", "discriminates", "within this frozen 20-sample
  pilot". Never "tracks degradation" as an established fact, "causes", or "predicts" without
  qualification (`INTERPRETATION_BOUNDARIES.md` section 10).

## 12. Relation to existing results (non-independence)

Some components duplicate already observed Phase-2D quantities:
- Analysis B equals 3B S4 (raw, mild + medium; `PHASE2D_RESULTS.md` section C).
- Analysis C equals 3B S2 (delta from clean; `PHASE2D_RESULTS.md` section D).
- A clean-stage, future-target analysis exists (F1-clean, `PHASE2D_RESULTS.md` section F.1). It
  uses a different population (clean current-stage rows) and target, so it is not Analysis A.

Therefore:
- **Not a confirmatory test.** This corrective analysis is not an independent confirmatory test, and
  writing this protocol does not make the known S2/S4 values unseen.
- **What is new.** Its contribution is the explicitly pre-specified same-row static-difficulty
  baseline (A), the paired current-minus-clean difference (D), the within-sample concordance (E),
  the stage-only baseline (F) and the interpretation framework (section 11).
- **Classification.** It is a pre-specified corrective analysis within an exploratory pilot.

## 13. Deferred (not addressed by this protocol)

Each requires its own separately frozen protocol:
- 7B semantic correctness and response-format sensitivity;
- repetition-penalty / EOS frequency analysis;
- post-recovery sensitivity (rows from samples incorrect at clean);
- ground-truth synonym / hypernym issues;
- label-free, deployable-population analysis;
- token-diagnostic warning features;
- delta-from-previous and future-target variants of RQ2;
- validation on a larger, independently selected sample.

## 14. Protocol freeze rule

- **Freeze before execution.** This document is committed before the evaluator is written or run.
  The evaluator must pin this document's committed SHA-256 and stop if it changes.
- **No retrospective change.** No element of sections 3-11 may be changed after any RQ2 statistic
  has been computed.
- **Deviations.** Any deviation requires a new, versioned protocol that is recorded as a deviation.

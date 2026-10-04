# RQ2 interpretation: static difficulty versus within-sample change (3B pilot)

**Status: post-result reviewed interpretation of the frozen RQ2 analysis.**

This document was written after the RQ2 results were observed. The protocol
(`docs/research_freeze/RQ2_DIFFICULTY_VS_DEGRADATION_PROTOCOL.md`) was frozen
before the unseen analyses were run. The interpretation below was not. It is
not pre-registered, it was not specified before the results, it is not
confirmatory, and it is not an independent validation.

The machine-generated results in `results/rq2_difficulty_degradation/` (in
particular `RQ2_RESULTS.md` and the CSV files beside it) remain authoritative
for every numerical value. All values below are copied from those files; no
statistic was newly calculated for this document. If a value here ever
disagrees with the frozen output files, the output files are correct.

## 1. Reviewed global interpretation

**Pattern B: within-sample stage-varying information.**

> Within this frozen 20-sample pilot, within-sample stage-varying uncertainty
> information under corruption contributes to next-stage exact-match failure
> discrimination beyond static clean difficulty.

> This evidence is consistent with degradation-related warning information,
> but it does not by itself establish that visual corruption is the causal
> mechanism.

Patterns A-D are the interpretive archetypes pre-specified in protocol
section 11. The evaluator does not assign a label. The Pattern-B label is a
post-result judgement about the overall structure of the evidence, made under
those archetype rules.

## 2. Why Pattern B: the E1-E4 evidence components

Population for every component: Qwen2.5-VL-3B, frozen one-step target
(C->W positive, C->C negative), currently exact-match-correct mild and medium
FROM stages; n = 130 (15 C->W / 115 C->C), 18 eligible sample clusters,
9 positive sample clusters, prevalence 0.115. Intervals are 95% cluster
bootstrap percentile intervals (B = 10000). Their position relative to the
reference value is descriptive only.

### E1: static clean difficulty (Analysis A, R_clean AUROC, reference 0.5)

| metric | AUROC [95% CI] | CI vs 0.5 |
|---|---|---|
| `mean_generated_token_probability` | 0.617 [0.423, 0.809] | includes |
| `min_generated_token_probability` | 0.698 [0.491, 0.883] | includes |
| `mean_predictive_entropy` | 0.677 [0.491, 0.857] | includes |
| `max_predictive_entropy` | 0.742 [0.539, 0.915] | entirely above |
| `mean_token_nll` | 0.641 [0.448, 0.830] | includes |

- Only `max_predictive_entropy` has its interval entirely above 0.5. The
  other four intervals include 0.5.
- There is therefore some descriptive evidence of static sample difficulty,
  but it is not qualitatively coherent across multiple metrics.
- The overall result is therefore not classified as Pattern A.
- The isolated max-entropy result is not used on its own to force Pattern C,
  because E1 is not coherent across metrics.
- Even so, `max_predictive_entropy` provides evidence that static clean
  difficulty may contribute to discrimination for at least one metric. This
  result is not dismissed.

### E2: current minus clean (Analysis D, paired AUROC difference, reference 0)

| metric | AUROC difference [95% CI] | CI vs 0 |
|---|---|---|
| `mean_generated_token_probability` | 0.199 [0.043, 0.382] | entirely above |
| `min_generated_token_probability` | 0.114 [0.000, 0.261] | includes |
| `mean_predictive_entropy` | 0.125 [0.001, 0.265] | entirely above |
| `max_predictive_entropy` | 0.039 [-0.054, 0.154] | includes |
| `mean_token_nll` | 0.181 [0.040, 0.341] | entirely above |

- The intervals for mean probability, mean entropy and mean token NLL lie
  entirely above 0.
- The interval for min probability includes 0 exactly at its lower endpoint.
- The interval for max entropy includes 0.
- For several metrics, this is evidence that current-stage uncertainty
  carries ranking information beyond the same-row clean baseline.

Secondary descriptive context only, which does not determine the global
pattern: the paired AUPRC differences are 0.311 [0.039, 0.573],
0.285 [-0.006, 0.453], 0.141 [0.012, 0.507], 0.109 [-0.044, 0.270] and
0.349 [0.042, 0.560], in the metric order of the table above.

### E3: change from clean (Analysis C, Delta_clean AUROC, reference 0.5)

| metric | AUROC [95% CI] | CI vs 0.5 |
|---|---|---|
| `mean_generated_token_probability` | 0.683 [0.493, 0.859] | includes |
| `min_generated_token_probability` | 0.648 [0.498, 0.784] | includes |
| `mean_predictive_entropy` | 0.708 [0.514, 0.888] | entirely above |
| `max_predictive_entropy` | 0.681 [0.516, 0.831] | entirely above |
| `mean_token_nll` | 0.678 [0.477, 0.861] | includes |

- Both entropy metrics have intervals entirely above 0.5.
- The two probability metrics and mean token NLL include 0.5.
- E3 is therefore supportive but mixed. Delta_clean alone does not establish
  the conclusion.

### E4: within-sample concordance (Analysis E, reference 0.5)

Informative samples (at least one C->W and one C->C row): **7**. Support
status: `interval_estimated`. Under the protocol section 8 rule, 4 or more
informative samples permit a point estimate with an interval.

| metric | R_current macro concordance [95% CI] | CI vs 0.5 |
|---|---|---|
| `mean_generated_token_probability` | 0.742 [0.626, 0.862] | entirely above |
| `min_generated_token_probability` | 0.742 [0.626, 0.862] | entirely above |
| `mean_predictive_entropy` | 0.763 [0.651, 0.875] | entirely above |
| `max_predictive_entropy` | 0.763 [0.651, 0.875] | entirely above |
| `mean_token_nll` | 0.742 [0.626, 0.862] | entirely above |

For every metric, the R_current and Delta_clean concordances are identical
(`identical_to_other_predictor = True`) and have 0 float-tie-affected pairs.

- E4 is the strongest corrective evidence against a purely static
  sample-difficulty explanation.
- The comparisons are made within the same image/question sample, so
  between-sample difficulty is held constant.
- The R_current and Delta_clean concordances are one evidence source, not
  two replications. Within a sample R_clean is constant, so both predictors
  order every within-sample pair identically.
- Corruption family and stage are not held constant: a within-sample pair can
  compare rows from different families and stages. E4 therefore does not
  identify a causal corruption mechanism.

## 3. Stage-only context (Analysis F)

| predictor | AUROC [95% CI] | AUPRC [95% CI] | prevalence |
|---|---|---|---|
| stage_score (mild = 1, medium = 2) | 0.499 [0.331, 0.678] | 0.115 [0.056, 0.203] | 0.115 |

For comparison, the current-stage uncertainty AUROCs (Analysis B) range from
0.781 to 0.822. All five of their intervals lie entirely above 0.5.

- In this pilot, mild-versus-medium position alone does not discriminate
  next-stage failure.
- The current uncertainty signal is therefore not adequately explained by
  sequence position alone.
- This comparison does not control for all confounding by corruption family
  or stage.

## 4. Why not Pattern A, C or D

**Why not Pattern A (predominantly static difficulty).** Static clean
discrimination (E1) is not coherent across multiple metrics, and E2 and E4
provide incremental and within-sample evidence.

**Why not Pattern C (mixed).** The clean baseline shows an isolated signal
for max entropy, but E1 is not coherent across multiple metrics. Under the
frozen archetype rules, this is not enough to assign a global
static-difficulty component.

**Why not Pattern D (inconclusive).** The evidence is not broadly
contradictory:

- all five current-stage AUROCs are above chance by interval;
- E4 is coherent across all five metrics;
- several E2 comparisons lie entirely above 0;
- the stage-only baseline is near chance.

Even so, the individual E1, E2 and E3 results are heterogeneous across
metrics. The Pattern-B judgement rests on their overall structure, not on
uniform agreement.

## 5. Metric redundancy

The five metrics are not five independent confirmations. For many
single-token answers, mean probability and min probability can coincide, and
mean entropy and max entropy can coincide (`PHASE2D_METHODS.md` section 16).
Agreement within either pair must not be read as independent replication.

The Pattern-B interpretation rests on the overall structure of E2, E3 and E4,
not on a count of metrics whose intervals exclude the reference value. No
significance test was performed, and no p-values were computed.

## 6. Pilot limitations

- Primary RQ2 population: 130 rows; 15 C->W; 115 C->C; 18 eligible sample
  clusters; 9 positive sample clusters.
- Within-sample informative samples: 7.
- 20 frozen image/question samples in total.
- The target is exact-match correctness, unchanged from the frozen
  definition.
- Qwen2.5-VL-3B only. 7B is excluded (`INTERPRETATION_BOUNDARIES.md`
  sections 2-4).
- Post-recovery rows remain included.
- The pooled corruption families have non-equivalent severity steps.
- Analysis E can compare rows from different families and stages within one
  sample.
- With this small number of clusters, percentile cluster-bootstrap intervals
  may under-cover. They are descriptive.
- This remains an exploratory pilot. A larger, independently selected
  validation is required before claiming stable effect magnitudes, operating
  thresholds or general VLM behaviour.

## 7. Defensible and non-defensible claims

Defensible:

- "Within this frozen 20-sample 3B pilot, current-stage token-level
  uncertainty discriminates next-stage exact-match failures, and corrective
  analyses provide evidence that this association is not explained solely by
  static clean sample difficulty."
- "Within-sample stage-varying uncertainty information under corruption is
  associated with impending exact-match failure."

Not defensible:

- uncertainty causally tracks degradation;
- corruption causes the uncertainty increase identified here;
- this is a deployed early-warning system;
- the AUROC magnitude will generalize;
- the operating threshold is established;
- all VLMs behave this way;
- 7B behaves the same way;
- 3B is more robust or more reliable than 7B.

## 8. Provenance

| item | value |
|---|---|
| Protocol commit | `8a62c4f114c66534c24b997ce2ed4c69b4837e00` |
| Evaluator commit | `1357f447078b1570101fb727981f05ba4bf09f5f` |
| Frozen results commit | `ef9818ef71f33d9bb07e6f09e5890bf277f3fad5` |
| Official `--run` count | 1 |
| Byte-identical `--check` | passed |
| Alternative analyses after seeing RQ2 | 0 |
| Post-result parameter changes | 0 |

This interpretation document was written after the RQ2 results were
observed. The protocol, evaluator and result files listed above were not
changed in producing it.

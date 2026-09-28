# vlm-early-warning-reliability
Research project on Vision-Language Models for early warning and reliability estimation, including experiments, evaluation pipelines, and reproducible benchmarks.
## Darkness Corruption Analysis

### Objective

The darkness experiment studies how Qwen2.5-VL-3B-Instruct behaves as image brightness progressively decreases and whether uncertainty/confidence metrics can provide an early warning before the model gives an incorrect answer.

The analysis follows the corruption trajectory:

- Clean
- Mild darkness: brightness factor = 0.75
- Medium darkness: brightness factor = 0.50
- Severe darkness: brightness factor = 0.25

The analysis focuses on samples that were correct on the clean image and tracks how their predictions and uncertainty metrics change as darkness increases.

---

### Metrics analysed

For every corruption stage, the following model-confidence / uncertainty metrics are tracked:

- Mean generated-token probability
- Minimum generated-token probability
- Mean predictive entropy
- Maximum predictive entropy
- Mean token negative log-likelihood (NLL)

Two types of deltas are also analysed.

#### Delta from clean

Each corrupted stage is compared directly with the clean baseline:

- Mild - Clean
- Medium - Clean
- Severe - Clean

This measures the total drift from the original clean behaviour.

#### Delta from previous stage

Each stage is compared with the immediately preceding stage:

- Mild - Clean
- Medium - Mild
- Severe - Medium

This helps identify sudden changes between consecutive corruption severities.

---

### Darkness failure groups

Among the clean-correct samples analysed for darkness:

| Failure group | Number of samples |
|---|---:|
| Never fail | 15 |
| First fail at Mild | 0 |
| First fail at Medium | 1 |
| First fail at Severe | 1 |

Therefore, no sample first failed at mild darkness.

The two observed darkness failures were:

1. Medium-first-failure:
   - Image ID: `2384946`
   - Correct clean answer: `girl`
   - Prediction changes to: `woman`
   - First failure stage: Medium

2. Severe-first-failure:
   - Image ID: `2372873`
   - Correct answer: `tongs`
   - Prediction changes to: `skewer`
   - First failure stage: Severe

---

### Never-fail reference ranges

The 15 never-failing samples are used as the reference population.

Because the sample size is small, all genuine never-fail samples are retained when defining the operational reference range.

The operational range is therefore:

`observed minimum -> observed maximum`

for each metric and each severity.

A conservative `3 x IQR` rule is also calculated to flag unusually extreme never-fail observations, but these samples are not removed from the reference range.

This is important because a statistically unusual sample may still represent valid model behaviour.

---

### Outlier observations

Using the earlier `1.5 x IQR` exploratory analysis, five distinct never-fail samples were flagged as unusual in at least one metric:

- `2332903`
- `2342823`
- `2352191`
- `2372563`
- `2410522`

These samples were NOT deleted from the never-fail population.

Reason:

All five samples remain correct through the darkness trajectory, so excluding them could artificially narrow the normal range and create false warning thresholds.

They are therefore treated as:

`unusual but successful model behaviour`

rather than invalid data.

One important example is image `2352191`, for which the model remains correct despite relatively high uncertainty.

This demonstrates that:

> High entropy or low probability alone does not necessarily imply failure.

---

## Key Darkness Findings

### 1. No first failure occurs at Mild darkness

No clean-correct sample first becomes incorrect at brightness factor `0.75`.

The first observed failures begin at Medium and Severe darkness.

This suggests that, for the current pilot, the transition around Medium darkness deserves particular attention.

---

### 2. Severe-failure sample shows a genuine pre-failure warning

Image `2372873` follows the trajectory:

`Tongs -> Tongs -> Tongs -> Skewer`

The model is still correct at Medium darkness but fails at Severe darkness.

At Medium, several uncertainty signals have already deteriorated.

Important values:

| Metric | Clean | Mild | Medium | Severe |
|---|---:|---:|---:|---:|
| Mean probability | 0.885 | 0.899 | 0.758 | 0.479 |
| Min probability | 0.797 | 0.817 | 0.538 | 0.105 |
| Mean entropy | 0.663 | 0.612 | 1.444 | 2.129 |
| Max entropy | 1.189 | 1.120 | 2.764 | 4.787 |
| NLL | 0.127 | 0.111 | 0.321 | 1.023 |

At Medium, while the answer is still correct:

- Minimum token probability is below the observed never-fail Medium range.
- Maximum predictive entropy is above the observed never-fail Medium range.
- Delta minimum probability from clean is outside the never-fail delta range.
- Delta mean entropy from clean is outside the never-fail delta range.
- Delta maximum entropy from clean is outside the never-fail delta range.

The same pattern is visible when comparing Medium with Mild.

This is currently the strongest candidate for an early-warning signature.

Candidate pattern:

`minimum token probability decreases strongly`
+
`predictive entropy increases strongly`
+
`answer is still correct`

followed by failure at the next severity.

---

### 3. Minimum probability may be more informative than mean probability

For image `2372873` at Medium:

- Mean token probability remains inside the never-fail range.
- Minimum token probability falls outside the never-fail range.

This suggests that averaging token probabilities can hide one particularly weak generated token.

Therefore, minimum token probability should be monitored separately rather than relying only on mean probability.

---

### 4. Maximum entropy may reveal local uncertainty hidden by mean entropy

A similar effect is observed for predictive entropy.

At Medium for the future severe-failure sample:

- Mean entropy remains within the absolute never-fail Medium range.
- Maximum entropy exceeds the never-fail range.

This suggests that maximum predictive entropy may expose a highly uncertain token even when average uncertainty appears acceptable.

---

## Girl -> Woman Failure Case

Image `2384946` gives another important type of failure.

Trajectory:

`Girl -> Girl -> Woman -> Woman`

The first incorrect answer appears at Medium darkness.

However, this failure behaves very differently from the `tongs -> skewer` case.

At the Medium failure point:

- Mean probability increases relative to clean.
- Entropy decreases relative to clean.
- NLL decreases relative to clean.

Therefore, the model becomes wrong without showing the usual pattern of increasing uncertainty.

This is an example of a possible:

`confident semantic-category switch`

rather than a straightforward uncertainty-driven failure.

---

### Possible age-category confusion

The substitution:

`girl -> woman`

has also been observed under another corruption condition during the broader project.

This raises a hypothesis that visual corruption may cause the model to preserve the broad concept:

`female person`

while losing finer age-related information required to distinguish:

`girl` from `woman`.

This is currently only a hypothesis and should not yet be presented as a confirmed model weakness.

A future targeted experiment should investigate:

- girl -> woman
- woman -> girl
- boy -> man
- man -> boy

under different corruption types.

This would help determine whether visual degradation systematically causes fine-grained age-category collapse.

---

### Suggested diagnostic experiment for Girl/Woman confusion

Possible follow-up tests include:

1. Open-ended question using the original prompt.
2. Forced-choice question:
   `Is the person a girl or a woman?`
3. Crop the target person and ask the same question again.
4. Compare behaviour across darkness, blur, noise and JPEG corruption.

These tests may help separate:

- visual age-cue degradation,
- language-generation preference,
- localisation/attention failure.

---

## Two different failure mechanisms currently observed

The darkness pilot suggests that failures may not share one universal confidence pattern.

### Type A: Degradation-driven uncertainty failure

Example:

`tongs -> skewer`

Characteristics:

- Probability deteriorates.
- Entropy increases.
- Minimum probability becomes abnormal.
- Maximum entropy becomes abnormal.
- Warning signs appear before the answer becomes incorrect.

This is the strongest candidate for early-warning monitoring.

### Type B: Confident semantic switch

Example:

`girl -> woman`

Characteristics:

- Answer becomes incorrect.
- Probability does not necessarily decrease.
- Entropy does not necessarily increase.
- The model may become more confident while wrong.

This demonstrates that confidence-only monitoring may miss certain semantic failures.

---

## Answer stability

The 15 never-failing samples remain semantically stable throughout the darkness trajectory.

The two observed failure cases change answer at the stage where the failure occurs:

- `girl -> woman`
- `tongs -> skewer`

Therefore, answer transition is currently a strong indicator of the actual failure event.

However, answer change is primarily a failure detector rather than an early-warning signal because it occurs at the same point as the observed error.

Future work should also use semantic matching so that harmless wording changes or synonyms are not automatically counted as failures.

---

## Current candidate warning logic

The current evidence suggests that a future monitoring system may require multiple signals rather than one threshold.

A conceptual monitoring scheme could be:

### GREEN

- Answer remains stable.
- Confidence/uncertainty metrics remain within the never-fail envelope.
- Clean-relative deltas remain within normal ranges.

### YELLOW

- Answer is still correct/stable.
- Multiple independent metrics leave the never-fail range.
- Especially important:
  - minimum token probability decreases,
  - maximum predictive entropy increases,
  - corresponding deltas from clean become abnormal.

### RED

- Answer changes semantically from the previously stable prediction,
- particularly when accompanied by abnormal uncertainty metrics.

This is currently a research hypothesis, not a final threshold system.

---

## Important limitation

The darkness experiment currently contains only:

- 15 never-failing samples,
- 1 medium-first-failure sample,
- 1 severe-first-failure sample.

Therefore, the observed patterns should be treated as:

`candidate warning signatures`

and not universal thresholds.

The next important step is to check whether similar patterns occur across:

- Gaussian blur
- Noise
- JPEG compression

If the same warning signals repeatedly appear across multiple corruption types and multiple samples, they will provide stronger evidence for a general early-warning mechanism.

---

## Darkness analysis scripts

Main scripts currently used:

- `scripts/analyze_dark_trajectories.py`
- `scripts/split_dark_failure_groups.py`

Darkness analysis outputs are stored under:

- `results/dark_analysis/`

The analysis includes trajectory-level results, failure-group separation and confidence/uncertainty comparisons across corruption severity.
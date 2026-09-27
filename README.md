# vlm-early-warning-reliability
Research project on Vision-Language Models for early warning and reliability estimation, including experiments, evaluation pipelines, and reproducible benchmarks.
Gaussian Blur Analysis
1. Purpose
This folder documents the Gaussian-blur robustness analysis for the VLM early-warning reliability project.
The purpose of the blur experiment was not only to measure when the model becomes incorrect under increasing blur, but also to investigate whether confidence/uncertainty signals begin changing before the actual failure occurs.
The analysis focuses on:
- model correctness across Clean → Mild → Medium → Severe blur,
- first-failure severity,
- sample-level trajectories,
- confidence/uncertainty changes,
- candidate early-warning patterns,
- outliers and false-alarm cases,
- whether a single trigger can reliably predict failure.
2. Blur Conditions
Gaussian blur was applied to the same frozen 20-sample GQA pilot.
Blur severity:
Condition	Gaussian blur radius
Clean	0
Mild	1
Medium	3
Severe	5


Each corrupted image was generated from the clean original.
The experiment therefore contains:
- 20 Clean conditions
- 20 Mild conditions
- 20 Medium conditions
- 20 Severe conditions
Total trajectory rows:
20 × 4 = 80
3. Validation
The blur analysis passed the trajectory validation checks.
- Long rows: 80
- Wide rows: 20
- Unique samples: 20
- Duplicates: 0
- Missing conditions: 0
- NaN/Inf values: 0
- Clean metrics matched the original clean baseline: True
- Blur JSON files matched: 60/60
This confirmed that every sample had the expected Clean, Mild, Medium, and Severe condition.
4. Accuracy Across Blur Severity
The observed correctness was:
Condition	Correct	Incorrect	Accuracy
Clean	17	3	85%
Mild	17	3	85%
Medium	13	7	65%
Severe	9	11	45%


Main observation:
- Mild blur did not reduce overall exact-match accuracy.
- The major degradation began at Medium blur.
- Severe blur caused further deterioration.
However, the same total accuracy can hide important sample-level changes, so trajectory analysis was necessary.
5. First-Failure Groups
For the 20 samples:
First failure severity	Count
Clean	3
Mild	0
Medium	4
Severe	4
Never	9


The three samples marked clean were already incorrect before blur was applied.
They must not be interpreted as blur-caused failures.
The known Clean errors were:
- 2340293: ground truth path, model sidewalk
- 2385984: ground truth vase, model plant
- 713470: ground truth lake, model Water
Therefore, among the 17 Clean-correct samples:
- 4 first failed at Medium,
- 4 first failed at Severe,
- 9 never failed.
6. Main Analysis Files
The main analysis outputs include:
- trajectory_long.csv
- trajectory_wide.csv
- validation_summary.json
- failure-group CSV files
- sample_level_early_warning.csv
trajectory_long.csv
Contains one row per sample-condition combination.
Useful for:
- plots,
- severity-level statistics,
- group comparisons.
trajectory_wide.csv
Contains one row per sample.
Useful for:
- comparing Clean/Mild/Medium/Severe side by side,
- inspecting individual trajectories,
- finding first-failure severity,
- examining deltas.
7. Main Metrics
The blur analysis focused on:
Mean generated-token probability
Average probability of the token(s) generated in the answer.
- Higher → stronger confidence
- Lower → weaker confidence
Minimum generated-token probability
The smallest generated-token probability.
Useful for identifying one weak token inside a multi-token answer.
Mean predictive entropy
Measures uncertainty in the token probability distribution.
- Lower entropy → more concentrated distribution
- Higher entropy → more uncertainty
Maximum predictive entropy
The largest token-level predictive entropy in the generated answer.
Useful for detecting a highly uncertain token even when the mean is moderate.
Mean token NLL
Negative Log-Likelihood of the generated answer tokens.
- Lower NLL → generated answer was more probable
- Higher NLL → generated answer was less probable
A typical deterioration pattern would be:
- Probability ↓
- Entropy ↑
- NLL ↑
but this pattern did not occur universally.
8. Delta Convention
The main blur trajectory analysis used clean-relative deltas.
Examples:
mild_delta = Mild - Clean
medium_delta = Medium - Clean
severe_delta = Severe - Clean
For probability:
- negative delta generally means confidence decreased.
For entropy and NLL:
- positive delta generally means uncertainty increased.
These deltas help compare each sample against its own Clean baseline instead of relying only on absolute thresholds.
9. Medium-First-Failure Samples
The four samples that first failed at Medium were:
- 2332903
- 2372563
- 2384946
- 2401001
The key question was:
Did their Mild-stage metrics already show warning signs while they were still correct?

Sample 2332903
This sample showed a clear warning at Mild.
Approximate trajectory from Clean → Mild:
- Mean probability: 0.680 → 0.538
- Mean entropy: 1.266 → 1.764
- Mean NLL: 0.386 → 0.621
This is a classic deterioration pattern:
- Probability ↓
- Entropy ↑
- NLL ↑
while the sample was still correct at Mild.
It then failed at Medium.
This is the type of behavior the early-warning idea is trying to detect.
Sample 2372563
This sample behaved very differently.
From Clean → Mild:
- Mean probability increased from about 0.846 → 0.934
- Mean entropy decreased from about 0.566 → 0.301
So the model appeared more confident, not less confident, before eventually failing.
This is important because it demonstrates a possible:
silent / overconfident failure
A warning system based only on:
- falling probability,
- rising entropy,
- rising NLL,
could miss this type of failure.
Sample 2384946
This sample also showed that correctness and confidence do not always move together.
The answer changed in a way that caused exact-match failure, while confidence-related metrics did not necessarily signal obvious deterioration.
This is another reason why a single confidence threshold is unlikely to work universally.
Sample 2401001
This sample showed a weaker or mixed pre-failure pattern rather than a strong, clean warning.
Therefore, even among samples that fail at the same severity, the pre-failure behavior is heterogeneous.
10. Candidate Mild-Stage Warning Signals for Medium Failure
When the four Medium-failure samples were compared with the nine Never-fail samples, some candidate patterns appeared at Mild.
Exploratory findings included:
Probability delta
A Clean → Mild mean-probability change of approximately:
Δ probability < -0.026
identified around 3/4 Medium-failure samples while producing 0/9 false alarms among the Never-fail samples in this pilot.
NLL delta
A Clean → Mild NLL increase of approximately:
Δ NLL > +0.058
also identified around 3/4 Medium-failure samples.
Entropy delta
A Clean → Mild entropy increase of approximately:
Δ entropy > +0.19
identified fewer Medium-failure cases, around 2/4.
These are exploratory pilot observations only.
They are not final thresholds.
11. Severe-First-Failure Samples
The four samples that first failed at Severe were:
- 2353402
- 2370567
- 2372873
- 2410522
For these samples, the Medium condition was examined as the possible warning stage because they were still correct at Medium and failed at Severe.
Some useful separation appeared in absolute Medium-stage uncertainty values.
Exploratory observations included:
- Mean probability below approximately 0.60
- Mean entropy above approximately 1.4
- Mean NLL above approximately 0.51
These candidate values detected the Severe-failure group reasonably well in this pilot, but they also produced false alarms among some Never-fail samples.
Therefore, they cannot be treated as universal thresholds.
12. Combined Mild-Stage Pattern
Across the eight samples that later failed at Medium or Severe, a rough Mild-stage absolute signature was also observed:
- probability below approximately 0.652,
- entropy above approximately 0.834,
- NLL above approximately 0.428.
This combination appeared in several future-failing samples.
However:
- not all future failures matched it,
- some Never-fail samples also showed abnormal values,
- some failures became more confident before failing.
Therefore, this pattern is useful as a hypothesis, not as a final decision rule.
13. Important Outliers
The outliers were especially important because they showed why simple thresholds are dangerous.
Never-fail sample with very high uncertainty
Sample 2352191 remained correct despite unusually high uncertainty.
At Clean, it had approximately:
- Mean probability: 0.1858
- Mean entropy: 4.4917
- Mean NLL: 1.6829
Despite these extreme values, it remained correct.
This demonstrates:
High entropy or low confidence does not automatically mean failure.

A simple rule such as:
entropy > X → warning/failure
would create false alarms.
Never-fail sample with strong degradation
Sample 2400861 remained correct despite large degradation at Severe.
Its Severe-vs-Clean changes included approximately:
- probability delta: -0.479
- entropy delta: +1.632
Yet it still remained correct.
This shows that even a large deterioration relative to Clean does not guarantee that the model will cross into an incorrect answer.
14. Why No Single Universal Trigger Was Accepted
The blur analysis did reveal several useful candidate warning patterns, but no single metric or threshold worked across all cases.
The main reasons were:
1. Some failing samples showed classic deterioration:
   - probability ↓
   - entropy ↑
   - NLL ↑
2. Some failing samples became more confident before failing.
3. Some Never-fail samples had extremely high uncertainty.
4. Some Never-fail samples showed large negative probability deltas and large positive entropy deltas but still remained correct.
5. Different samples had very different Clean baselines.
Therefore:
A single absolute probability, entropy, NLL, or delta threshold is not sufficient at this stage.

15. Main Scientific Observation
The most useful conclusion from the blur analysis is not a final threshold.
It is the observation that failure behavior is heterogeneous.
There appear to be multiple types of trajectories:
A. Clear pre-failure deterioration
Probability falls, entropy/NLL rise, then failure occurs.
Example: 2332903
B. Silent / overconfident failure
Confidence improves or remains strong before the answer becomes wrong.
Example: 2372563
C. High-uncertainty but robust
The model looks uncertain but remains correct.
Example: 2352191
D. Strong degradation but still correct
Large metric changes occur without failure.
Example: 2400861
This means the early-warning system will probably need to use multiple signals and trajectory information, not one fixed threshold.
16. Current Working Hypothesis
The blur experiment supports the broader project hypothesis:
Early warning may be possible for some failures, but reliability monitoring must distinguish true pre-failure deterioration from naturally uncertain or robust samples.

The most promising direction is therefore to combine:
- absolute confidence/uncertainty,
- sample-relative change from Clean,
- local severity-to-severity trajectory,
- correctness history,
- multiple metrics together.
17. Important Cautions
This analysis is based on only 20 samples.
Among the 17 Clean-correct samples:
- only 4 first fail at Medium,
- only 4 first fail at Severe,
- 9 never fail.
Therefore:
- candidate thresholds must not be presented as validated rules,
- no statistical significance claim should be made from this pilot alone,
- outliers should not be removed simply because they are unusual,
- Clean errors should not be attributed to Gaussian blur,
- exact-match answer changes must be interpreted carefully,
- confidence and correctness are related but not equivalent.
The current analysis is exploratory and is intended to identify patterns worth validating on a larger sample.
18. Main Takeaway
Gaussian blur clearly reduced model accuracy as severity increased:
85% → 85% → 65% → 45%
But the more important result is that the internal confidence/uncertainty trajectory was not uniform across samples.
Some failures showed detectable deterioration before the answer became wrong.
Other failures occurred without the expected uncertainty warning.
Some highly uncertain samples remained correct.
Therefore, the blur analysis does not support one universal trigger yet.
Instead, it supports a more nuanced early-warning approach based on:
trajectory + multiple uncertainty signals + sample-specific baseline behavior.
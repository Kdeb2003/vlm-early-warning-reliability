# vlm-early-warning-reliability
Research project on Vision-Language Models for early warning and reliability estimation, including experiments, evaluation pipelines, and reproducible benchmarks.
Gaussian Noise Analysis
1. Purpose
This folder contains the analysis performed on the Gaussian-noise robustness experiment for the VLM early-warning reliability project.
The goal was not only to measure when the model becomes incorrect, but also to investigate whether confidence and uncertainty signals change before the actual failure occurs.
Main questions:
- How does correctness change from Clean → Mild → Medium → Severe noise?
- Which samples fail first at each severity?
- Which samples remain correct at all severities?
- Do probability, entropy, or NLL show a common pattern before failure?
- Can a possible early-warning trigger be identified?
- How should high-uncertainty but still-correct outliers be interpreted?
2. Analysis Files
Trajectory files
- trajectory_long.csv — one row per sample-condition combination.
- trajectory_wide.csv — one row per sample, with Clean/Mild/Medium/Severe values in separate columns.
- validation_summary.json — validation checks for the trajectory analysis.
Failure-group files
Inside failure_groups/:
- failure_group_counts.csv
- first_fail_mild.csv
- first_fail_medium.csv
- first_fail_severe.csv
- never_fail.csv
- noise_never_attribute_limits_corrected.csv
Analysis scripts
- scripts/analyze_noise_trajectories.py
- scripts/split_noise_failure_groups.py
3. Failure Groups
The analysis was performed on samples that were correct under the Clean condition.
Group	Number of samples
First failure at Mild	1
First failure at Medium	0
First failure at Severe	2
Never fail	14


Therefore, there are 17 clean-correct samples in the analyzed noise subset.
Important: first_fail_medium.csv does not contain a genuine Medium-first-failure sample. It is effectively a placeholder because no sample first failed at Medium.
4. Metrics Used
Mean generated-token probability
Average probability assigned to the token(s) the model actually generated.
- Higher value → stronger confidence.
- Lower value → weaker confidence.
Minimum generated-token probability
Lowest probability among the generated answer tokens.
This can reveal whether one token in a multi-token answer was much less certain than the others.
Mean predictive entropy
Entropy measures how spread out the model's probability distribution is.
- Lower entropy → probability is concentrated on fewer possibilities.
- Higher entropy → probability is distributed across more possibilities.
Higher entropy generally means greater uncertainty, but high entropy does not automatically mean the answer is wrong.
Mean token NLL
NLL = Negative Log-Likelihood.
For a generated token:
NLL = -log(probability)
- Lower NLL → generated token was more probable.
- Higher NLL → generated token was less probable.
A deterioration pattern often looks like:
- Probability ↓
- Entropy ↑
- NLL ↑
5. Two Different Types of Delta
Delta from Clean
Example:
medium_delta_mean_predictive_entropy_from_clean
means:
Medium entropy - Clean entropy
This measures how far a sample has moved from its original Clean baseline.
Delta from Previous Severity
Example:
medium_delta_mean_predictive_entropy_from_previous
means:
Medium entropy - Mild entropy
At each stage:
- Mild from previous = Mild - Clean
- Medium from previous = Medium - Mild
- Severe from previous = Severe - Medium
This is especially useful for identifying a possible sudden transition or trigger point.
6. Main Trigger Observation
The most interesting pattern appeared in the two samples that stayed correct at Medium but failed for the first time at Severe:
- 2372563
- 2410522
At the Mild → Medium transition, both showed simultaneous deterioration:
Sample	Δ Mean Probability	Δ Mean Entropy	Δ Mean NLL	Severe outcome
2372563	-0.1186	+0.2713	+0.1332	Fail
2410522	-0.1334	+0.3825	+0.2247	Fail


These values come from the from_previous columns.
So at Medium:
- mean probability decreased,
- entropy increased,
- NLL increased,
while the answer was still correct.
The actual incorrect answer appeared only at Severe.
This makes the Mild → Medium transition a possible early-warning stage.
7. Candidate Entropy Trigger
The clearest separation appeared in:
medium_delta_mean_predictive_entropy_from_previous
For the two future Severe failures:
- 2372563 → +0.2713
- 2410522 → +0.3825
Among the 14 never-failing samples, the largest observed Mild → Medium entropy increase was approximately:
+0.1932
This creates a temporary gap:
- Never-fail maximum ≈ +0.1932
- Future severe-failure minimum ≈ +0.2713
An exploratory warning boundary is therefore around:
Mild → Medium entropy delta > ~0.20
This is not a validated threshold. There are only two Severe-first-failure samples, so this must be treated as a candidate hypothesis.
8. Why Absolute Entropy Alone Cannot Be Used
A major finding is:
High entropy does not necessarily mean failure.

Some samples have very high uncertainty and still remain correct.
Therefore, a rule such as:
Entropy > threshold → failure
would create false alarms.
The trajectory of uncertainty appears more informative than the absolute value alone.
9. Important Outlier: Restaurant Sample (2352191)
Correct answer: restaurant
This sample remains correct under every noise level.
Condition	Mean probability	Mean entropy	Mean NLL	Correct
Clean	0.1858	4.4917	1.6829	Yes
Mild	0.6562	2.1486	0.4212	Yes
Medium	0.8372	1.2093	0.1777	Yes
Severe	0.3301	2.7520	1.1085	Yes


At Clean, it has:
- very low generated-token probability,
- extremely high entropy,
- relatively high NLL,
but the answer is still correct.
One-token interpretation
For this sample:
clean_num_non_special_answer_tokens = 1
This means the final answer restaurant was represented by one non-special generated token.
It does not mean the model considered only restaurant.
The model still had a full probability distribution over many possible next tokens.
Because the answer had one token:
P(restaurant) ≈ 0.1858
and:
NLL ≈ -log(0.1858) ≈ 1.683
which agrees with the recorded NLL.
The high entropy means probability mass was spread across many competing token possibilities even though restaurant was selected and was correct.
Interpretation:
Hard / uncertain but stable.
This sample should not automatically be removed. It is a useful counterexample showing:
uncertainty ≠ incorrectness
10. Second Important Outlier: 2372873
Correct answer: tongs
This sample remains correct at every severity.
Condition	Mean probability	Mean entropy	Correct
Clean	0.8847	0.6628	Yes
Mild	0.8517	0.9749	Yes
Medium	0.7803	1.0267	Yes
Severe	0.6717	1.5522	Yes


Unlike the restaurant sample, this sample gradually becomes less certain:
- probability decreases,
- entropy increases,
but it remains correct.
Interpretation:
Degrading but robust.
It may be moving toward instability but has not crossed the decision boundary within the tested noise range.
11. Distinguishing Different Behaviors
The current data suggests at least three useful behavioral categories.
A. Hard but stable
- High uncertainty may already exist at Clean.
- The sample remains correct.
- Uncertainty may even improve under some corrupted conditions.
Example: 2352191 — restaurant
B. Degrading but robust
- Confidence gradually weakens.
- Entropy gradually increases.
- The answer remains correct.
Example: 2372873 — tongs
C. Pre-failure deterioration
- The answer is still correct.
- Probability decreases.
- Entropy increases.
- NLL increases.
- The model fails at the following severity.
Examples:
- 2372563
- 2410522
This third behavior is currently the most relevant for the early-warning objective.
12. Mild-First-Failure Sample
There is one sample that fails for the first time at Mild.
This case does not follow the same simple deterioration pattern as the Severe-first-failure samples.
The model becomes wrong while some confidence-related metrics can actually appear stronger.
This shows that a model can become:
confidently wrong
Therefore, a universal early-warning rule based on a single metric is unlikely to be sufficient.
13. Current Working Interpretation
The current evidence suggests:
Absolute uncertainty may tell us that a sample is difficult, while the change in uncertainty may tell us whether the sample is becoming unstable.

This distinction is important.
A sample can have high entropy but remain stable. Another sample can have moderate entropy but show a sharp increase immediately before failure.
Therefore, trajectory-based monitoring may be more useful than fixed absolute thresholds.
14. Current Early-Warning Hypothesis
Working hypothesis:
A synchronized deterioration in confidence signals while the answer is still correct may indicate an approaching failure.

The current combination is:
- Mean generated-token probability ↓
- Predictive entropy ↑
- Token NLL ↑
especially when these changes occur suddenly between consecutive severity levels.
The Mild → Medium transition is currently the strongest candidate warning stage for the two Severe-first-failure samples.
15. Important Cautions
The dataset is still small:
- 1 Mild-first-failure sample
- 0 Medium-first-failure samples
- 2 Severe-first-failure samples
- 14 never-failing samples
Therefore:
- The ~0.20 entropy-delta boundary is not a final threshold.
- The pattern may change with a larger dataset.
- Outliers should not automatically be removed.
- High entropy alone should not be interpreted as failure.
- Probability, entropy, NLL, correctness, and trajectory should be interpreted together.
16. Why the Outliers Are Valuable
The outliers help test whether the warning system is meaningful.
A useful system should distinguish:
- high uncertainty but stable,
- gradual degradation without failure,
- sudden pre-failure deterioration.
If a rule labels every high-entropy sample as dangerous, samples such as 2352191 would create false positives.
Therefore, these outliers should be retained as important counterexamples during future validation.
17. Recommended Next Analysis
Next steps:
1. Increase the number of evaluated samples.
2. Compare failure and never-failure trajectories statistically.
3. Test the Mild → Medium entropy-delta signal on more future failures.
4. Evaluate probability, entropy, and NLL jointly.
5. Inspect top-k token probabilities for high-entropy outliers such as the restaurant sample.
6. Check whether similar pre-failure deterioration appears in other corruption types.
7. Measure false-positive and true-positive rates for candidate warning rules.
8. Avoid defining a final threshold until enough failure cases are available.
18. Current Takeaway
The most important result is not simply that stronger noise can reduce model performance.
The more interesting observation is that some failures may show a detectable change in uncertainty before the answer actually becomes incorrect.
At the same time, high uncertainty by itself is not enough to identify failure because some highly uncertain samples remain correct.
This supports the project's central idea:
The warning signal should focus on how the model's confidence/uncertainty trajectory changes, rather than relying only on one absolute confidence value.
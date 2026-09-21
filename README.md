# vlm-early-warning-reliability
Research project on Vision-Language Models for early warning and reliability estimation, including experiments, evaluation pipelines, and reproducible benchmarks.
## 10. Degradation Experiment Structure

For each of the 20 final pilot samples, the same image-question pair is
evaluated under:

- Clean
- Mild corruption
- Medium corruption
- Severe corruption

This procedure is repeated independently for each corruption family.

For four corruption types and three degraded severity levels, the pilot
contains:

- 20 clean conditions
- 60 dark conditions
- 60 blur conditions
- 60 noise conditions
- 60 JPEG conditions

Total: 260 image-condition evaluations.

The clean condition is shared across corruption families and is evaluated
only once.

The main analysis will compare:

- Answer accuracy
- Changes in generated answers
- Mean generated-token probability
- Minimum generated-token probability
- Predictive entropy

across corruption type and severity.
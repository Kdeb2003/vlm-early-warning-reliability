# Uncertainty / Risk Metric Specification

This document freezes the final uncertainty/risk metric set for the
Gaussian-blur / early-warning pilot. All metrics are computed from raw
`outputs.logits` (full-vocabulary probability distribution, float32
log-softmax, natural logarithm, entropy in nats), as already validated in
the clean single-sample and 20-sample pilots. All metrics exclude
special-token generation steps (e.g. EOS) from answer-level aggregation.

## A. Existing metrics

### mean_generated_token_probability
- **Definition:** the mean, across all non-special generated answer tokens,
  of `generated_token_probability` (the softmax probability assigned to the
  token actually generated at that step, over the full vocabulary).
- **Direction:** lower generally corresponds to more uncertainty; higher
  generally corresponds to more confidence.
- Excludes special tokens.

### min_generated_token_probability
- **Definition:** the minimum, across all non-special generated answer
  tokens, of `generated_token_probability`.
- **Direction:** lower generally corresponds to more uncertainty — this
  metric is sensitive to the single least-confident token in the answer,
  which the mean can dilute.
- Excludes special tokens.

### mean_predictive_entropy
- **Definition:** the mean, across all non-special generated answer tokens,
  of per-step predictive entropy `H_t = -sum_i p_t(i) * log(p_t(i))`,
  computed over the full vocabulary distribution at that step.
- **Convention:** natural logarithm; unit = **nats**.
- **Direction:** higher generally corresponds to more uncertainty.
- Excludes special tokens.

### num_non_special_answer_tokens
- **Definition:** the count of generated steps whose token is not a
  tokenizer special token (e.g. not EOS/PAD). This is the denominator `T`
  used by every mean-based metric in this document.
- Not itself an uncertainty direction — a bookkeeping/traceability metric.

## B. Newly derived metrics

### max_predictive_entropy
- **Definition:** take `predictive_entropy` for every non-special generated
  answer token and return the **maximum** value.
- **Convention:** natural logarithm; unit = nats (same as
  `mean_predictive_entropy`).
- **Direction:** higher generally corresponds to more uncertainty.
- **Why it matters:** `mean_predictive_entropy` can be diluted by a long
  answer with mostly low-entropy tokens; `max_predictive_entropy` surfaces
  the single most uncertain generation step, which a mean can hide.
- Excludes special tokens.

### mean_token_nll
- **Definition:** for every non-special generated answer token, take the
  negative log-probability `-log(generated_token_probability)`, then average
  across those tokens:

  ```
  mean_token_nll = -(1/T) * sum(log(p_t))
  ```

  where `T = num_non_special_answer_tokens`.
- **Convention:** natural logarithm (matches the entropy convention).
- **Direction:** higher generally corresponds to more uncertainty (lower
  confidence); lower (closer to 0) corresponds to more confidence.
- Excludes special tokens.

## Greedy-decoding consistency check vs. uncertainty metrics

Every generation step is validated with a hard-fail assertion:
`generated_token_id == argmax(outputs.scores[step])`, i.e. against the
**processed** per-step scores that `model.generate()` actually decodes from
(post logits-processing, including the checkpoint's inherited
`repetition_penalty = 1.05` — see `docs/model_selection.md`). This assertion
exists purely to confirm the decoding path behaved as expected under
`do_sample=False, num_beams=1`; it is a sanity check, not part of the
uncertainty methodology.

All uncertainty metrics in this document (`generated_token_probability`,
`predictive_entropy`, and every aggregate derived from them) are computed
from **raw** `outputs.logits`, unmodified by `repetition_penalty` or any
other logits processor, as originally specified. Raw logits and processed
scores can legitimately differ once a logits processor is active; validating
the decoding step against processed scores while computing uncertainty from
raw logits is intentional and keeps the probability/entropy interpretation
tied to the model's own unprocessed distribution rather than a
decoding-strategy-dependent one.

## Important caveats

- **Correctness and uncertainty are different quantities.** These metrics
  describe how confident/uncertain the model's own token distribution was —
  not whether the generated answer is factually correct.
- A model may be **correct but uncertain** (low probability / high entropy
  on a token sequence that still happens to match the ground truth).
- A model may be **wrong but confident** (high probability / low entropy on
  an incorrect answer).
- These metrics are **uncertainty/risk signals**, not guaranteed correctness
  detectors, and must not be interpreted as such without separate
  correctness evaluation.
- During corruption experiments (Gaussian blur and beyond), the **change
  relative to the same sample's clean baseline** will also be analyzed
  (e.g. corrupted-minus-clean deltas per metric, per sample).
- The metric definitions in this document must remain **identical** for
  clean and corrupted conditions — no metric may be redefined, rescaled, or
  computed differently depending on condition.

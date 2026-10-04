# Research questions and estimands (Checkpoint 17A freeze)

Status: research-question and estimand freeze for the remainder of the pilot.
Branch of origin: `kushal-research-freeze`, created from `origin/kushal-3b-7b-analysis`
at `ee576befce6186cf3b4a6ab2ad9a11824d3ba9c6`. Token-diagnostics evidence is cited read-only from
`origin/kushal-token-diagnostics` at `27eba6c0f3bd45a47dfb000fb96b9c4cad581a6f` (not merged).

This document introduces no new scientific result. Every number quoted below already exists in a
committed repository file, which is cited next to it. Its companion document is
[`INTERPRETATION_BOUNDARIES.md`](INTERPRETATION_BOUNDARIES.md).

## 1. Project status and scope

- **Controlled pilot.** 20 GQA image/question samples (validation-balanced, Hugging Face
  `lmms-lab-encoder/GQA`, revision `a6e72d6`), one question per unique image
  (`860f77b:docs/gqa_pilot_spec.md` sections 1-2, 6; frozen list
  `860f77b:data/pilot/gqa_pilot_manifest.csv`).
- **Models.** `Qwen/Qwen2.5-VL-3B-Instruct` at revision `c747f21f03e7d0792c30766310bd7d8de17eeeb3`
  and `Qwen/Qwen2.5-VL-7B-Instruct` at revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`
  (`configs/qwen2_5_vl_3b.yaml`, `configs/qwen2_5_vl_7b.yaml`).
- **Frozen generation.** bfloat16, `do_sample=False`, `num_beams=1`, `max_new_tokens=16`, one fixed
  short-answer prompt template, and the checkpoint-inherited `repetition_penalty=1.05`
  (`docs/model_selection.md`, section "Inherited generation parameters"). The 7B configuration
  equals the 3B configuration except for model id and revision (`docs/qwen2_5_vl_7b_inference.md`).
- **Corruption families.** Gaussian blur (radius 1/3/5), brightness reduction / darkness
  (factor 0.75/0.50/0.25), Gaussian noise (sigma 10/25/50), JPEG recompression (quality 70/40/15)
  (`scripts/make_blur_test.py`, `scripts/make_dark_test.py`, `scripts/make_noise_test.py`,
  `scripts/make_jpeg_test.py`).
- **Trajectory.** Within every family: clean -> mild -> medium -> severe. The 20 clean conditions
  are shared by all four families (`results/3b_7b_comparison/trajectories/TRAJECTORY_VALIDATION.md`,
  "Clean-baseline reuse").
- **Independent generation.** Every severity is generated directly from the decoded clean image and
  never from a previously corrupted image (comments and code in the four `make_*_test.py` scripts;
  `configs/gaussian_blur.yaml` `generation_rule`). For Gaussian noise one per-image base noise field
  is scaled by sigma, so the severities differ only in magnitude (`scripts/make_noise_test.py`).
- **Conditions.** 260 per model (20 clean + 4 families x 3 severities x 20), 520 in total, paired
  across models by the key `family/severity/image_id/question_id`
  (`results/3b_7b_comparison/PAIRING_VALIDATION.md`).
- **Frozen results.** Existing inference outputs, correctness labels and derived analysis tables
  remain frozen. The token-diagnostics rerun reproduced the original production records of both
  models bit-for-bit for all 260 conditions each (`origin/kushal-token-diagnostics:docs/token_diagnostics_results.md`
  section 6).
- **No training.** No training, fine-tuning or weight update is involved (`docs/model_selection.md`).

## 2. Historical development of the research question

This section records the history as it happened.

1. **Initial framing: robustness / uncertainty under corruption.** The first written design
   statement (`origin/ashmita:README.md`, section 10) says the main analysis will compare answer
   accuracy, changes in generated answers, mean and minimum generated-token probability and
   predictive entropy across corruption type and severity. No early-warning target, hypothesis or
   estimand was written down at project start. The repository README is a one-sentence project
   description.
2. **Data generation and descriptive analysis.** The 3B corruption runs (22-24 Sep), the
   independent per-family trajectory tables (Analysis B, 26 Sep), the 7B replication (28 Sep) and the
   descriptive 3B/7B comparison (commit `0c6c77c`) were completed and **observed** first. That
   comparison includes concurrent uncertainty-by-correctness tables.
3. **Formalization of the next-stage early-warning target.** The prospective one-step target
   (current stage correct, next stage incorrect) and its leakage boundary were formalized only
   afterwards, in Phase 2C (commit `2d4e0dd`,
   `results/3b_7b_comparison/phase2c_prefailure/PHASE2C_VALIDATION.md`).
4. **Pre-specified Phase-2D evaluation.** The Phase-2D evaluation protocol (commit `67e77e9`,
   `phase2d_warning/PHASE2D_METHODS.md`) was frozen before any warning-performance value was
   calculated. The results followed in commit `813296e`. The threshold protocol (commit `4cd57e2`,
   `phase2d_thresholds/THRESHOLD_METHODS.md`) was frozen before any threshold value was calculated,
   but **after** the threshold-free Phase-2D results were known. Its general form, a model-specific
   clean-quantile threshold for raw signals with candidate quantiles such as 0.90/0.95, had already
   been named in `PHASE2D_METHODS.md` section 14.

Accurate description: the Phase-2D primary evaluation is a **pre-specified analysis within an
exploratory pilot**. The overall research question was **not** pre-registered before the project
began, and the early-warning formulation evolved during the pilot after descriptive results had been
seen. Pre-specification protects the Phase-2D analysis against post-hoc selection among the
metrics, signal representations, targets and reporting rules specified in that protocol. It does not
make the overall pilot confirmatory.

## 3. Formal primary research question

**RQ1.** Within this controlled progressive-corruption pilot, among responses of a frozen VLM that
are exact-match correct at the current corruption stage, can token-level uncertainty signals
available at that current stage discriminate whether the response to the same image/question, in the
same corruption family, becomes exact-match incorrect at the immediately next severity stage?

Required components:

| component | meaning |
|---|---|
| current-stage signal | computed only from the current stage's generation (prefix-only) |
| next-stage outcome | exact-match correctness of the adjacent next severity of the same family |
| same trajectory | same model, image/question and corruption family |
| eligible states | current stage exact-match correct and a next stage exists |

RQ1 is evaluated separately for each model. The 3B analysis is the reference analysis. The 7B
analysis is governed by `INTERPRETATION_BOUNDARIES.md` sections 2-4.

## 4. Primary estimand

| element | definition | source |
|---|---|---|
| Population | eligible current stages of the frozen pilot: the FROM stage (clean, mild or medium) of an adjacent transition within one model/family/sample trajectory, where the FROM stage is exact-match correct | `PHASE2C_VALIDATION.md` "Definitions"; `PHASE2D_METHODS.md` section 3 |
| Positive event | C->W (next stage exact-match incorrect) | same |
| Negative event | C->C (next stage exact-match correct) | same |
| Excluded | W->W and W->C transitions (current stage incorrect); severe as a FROM stage (no next stage exists) | same |
| Predictor | one current-stage, risk-oriented token-level uncertainty signal. Primary: the five raw metrics, probabilities negated, entropies and NLL as stored | `PHASE2D_METHODS.md` sections 4-5 |
| Primary statistic | AUROC: the probability that a randomly selected positive eligible row receives a higher risk score than a randomly selected negative eligible row (ties count 1/2), estimated within one model | `PHASE2D_METHODS.md` section 7 |
| Secondary statistic | AUPRC / average precision, always shown with its prevalence baseline | `PHASE2D_METHODS.md` section 7 |
| Uncertainty quantification | cluster bootstrap over the 20 original `sample_group_key` values (seed 20260929, B = 10000, 95% percentile intervals) | `PHASE2D_METHODS.md` section 8 |
| Primary analysis | plan entry P1: one-step target, raw current-stage metrics, clean + mild + medium rows, 5 metrics x 2 models | `PHASE2D_METHODS.md` section 12 |

Existing supports (`PHASE2D_METHODS.md` section 11): 3B 198 eligible rows (17 C->W / 181 C->C) and
7B 162 rows (19 / 143); each model has positives in only 9 sample clusters; there are 18 (3B) and
17 (7B) eligible clusters.

**Statistical dependence.** Condition and transition rows are repeated observations of the same
underlying samples:
- each clean stage is reused by four family trajectories, so its clean rows repeat identical
  predictor values (`PHASE2C_VALIDATION.md` "Dependence and grouping");
- one trajectory contributes up to three rows;
- the same sample appears under four families and two models.

The experimental cluster for uncertainty estimation is the original image/question sample
(`sample_group_key` = `image_id/question_id`). **The pilot has 20 underlying sample clusters, not
hundreds of statistically independent samples.**

**Not a deployable population.** Eligibility requires knowing that the current answer is exact-match
correct, which uses ground truth (`PHASE2D_METHODS.md` section 17). The primary estimand is a
conditional scientific discrimination quantity. It is not the performance of an online alarm, which
would not know current correctness.

## 5. Secondary research questions (frozen conceptually; not executed in this checkpoint)

Each requires its own protocol, frozen in a later checkpoint before it is run.

- **RQ2 (degradation versus static difficulty).** Does within-sample change in uncertainty under
  corruption carry information about next-stage or later failure beyond the uncertainty, or sample
  difficulty, already visible at the clean baseline of the same sample?
- **RQ3 (corruption trajectories).** Within this pilot, how do exact-match failure and recovery
  patterns and uncertainty trajectories differ across Gaussian blur, darkness, Gaussian noise and
  JPEG recompression?
- **RQ4 (measurement validity / token mechanisms).** What do token-level candidate distributions and
  raw-versus-processed decoding behaviour reveal about the cases where aggregate token uncertainty
  and exact-match correctness disagree?
- **RQ5 (cross-model replication).** Does analogous next-stage failure discrimination appear for
  Qwen2.5-VL-7B under the same frozen conditions, once response-format and decoding effects are
  explicitly accounted for?
  - RQ5 must **not** assume that the current exact-match target is semantically comparable between
    3B and 7B (`INTERPRETATION_BOUNDARIES.md` sections 2-4).

## 6. Hypothesis status

- The project is an **exploratory controlled pilot**.
- RQ1 has existing **pre-specified** Phase-2D evidence (P1 in `phase2d_warning/PHASE2D_RESULTS.md`
  section B). That evidence belongs to a pre-specified analysis within an exploratory pilot.
- RQ2 and RQ4 arise from issues revealed during the pilot. RQ2 comes from the raw-versus-delta
  pattern in `PHASE2D_RESULTS.md` sections C-E. RQ4 comes from the 7B long-answer and
  repetition-penalty observations.
- RQ3 is descriptive.
- The token diagnostics are **exploratory / diagnostic / hypothesis-generating**
  (`origin/kushal-token-diagnostics:docs/token_diagnostics_results.md` section 13: "data
  acquisition / instrumentation only").
- No formal directional significance hypotheses (H1, H2, ...) exist in the repository, and none are
  introduced here. Phase 2D computes no p-values (`PHASE2D_METHODS.md` section 16).
- Confirmatory, population-level claims would need validation on a larger, independently and
  reproducibly selected sample, under a protocol frozen before that sample is evaluated.

## 7. Units and terminology

| term | definition |
|---|---|
| condition | one (model, family, severity, image_id, question_id) inference record; 260 per model. A condition row is an observation |
| trajectory | one (model, family, sample) sequence clean -> mild -> medium -> severe; 80 per model, 160 total |
| stage | one position of a trajectory: clean = 0, mild = 1, medium = 2, severe = 3 (`severity_index`) |
| transition | an adjacent stage pair: clean->mild, mild->medium, medium->severe |
| `sample_group_key` | `image_id/question_id`; the clustering unit for all resampling (20 values) |
| C->C | correct at both stages of a transition |
| C->W | correct at the FROM stage, incorrect at the TO stage: an exact-match failure transition |
| W->C | incorrect, then correct: an exact-match recovery transition |
| W->W | incorrect at both stages |
| baseline clean error | the clean stage is exact-match incorrect (`already_incorrect_clean`, `first_failure_stage = clean`); not a corruption-caused failure |
| recovery | any W->C transition. It never erases an earlier failure (`TRAJECTORY_VALIDATION.md` "Event definitions") |
| next-stage exact-match failure | the positive event of RQ1: a C->W transition observed from a currently correct stage |
| token-level uncertainty signal | an answer-level aggregate of the raw next-token distribution over non-special generated answer tokens: `mean_generated_token_probability`, `min_generated_token_probability`, `mean_predictive_entropy`, `max_predictive_entropy`, `mean_token_nll`. Raw `outputs.logits`, full-vocabulary float32 softmax, natural log; EOS/special steps excluded (`docs/uncertainty_metrics.md`) |

Condition rows are observations. `sample_group_key` is the clustering unit. Model, corruption
family and severity are experimental factors or contexts. They are not independent replicates.

## 8. Research claims allowed at this stage

Allowed claim forms, always with their qualifiers:

- "Within this frozen 20-sample pilot, ..."
- "current-stage token-level uncertainty discriminates next-stage exact-match failures among
  currently exact-match-correct states ..."
- "candidate early-warning signal"
- "one-step-ahead failure discrimination"

Not supported at this stage:

- a deployable early-warning system;
- a general VLM reliability estimator;
- a universal or production threshold;
- generalization to GQA as a whole or to VLMs in general;
- a causal effect of uncertainty on failure;
- "7B is less robust than 3B";
- "larger models have worse warning behaviour";
- "uncertainty tracks corruption-induced degradation" (open until RQ2 is answered under its own
  frozen protocol; `INTERPRETATION_BOUNDARIES.md` section 5).

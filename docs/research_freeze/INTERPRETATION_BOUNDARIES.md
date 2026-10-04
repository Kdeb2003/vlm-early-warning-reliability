# Interpretation boundaries (Checkpoint 17A freeze)

Companion to [`RESEARCH_QUESTIONS_AND_ESTIMANDS.md`](RESEARCH_QUESTIONS_AND_ESTIMANDS.md). These
boundaries govern all future analysis and writing in this pilot until a later frozen checkpoint
explicitly revises them. This document introduces no new scientific result. It cites existing
committed files only:

- `origin/kushal-3b-7b-analysis` at `ee576befce6186cf3b4a6ab2ad9a11824d3ba9c6` (this branch's base);
- `origin/kushal-token-diagnostics` at `27eba6c0f3bd45a47dfb000fb96b9c4cad581a6f` (read-only, not
  merged).

## 1. Frozen exact-match correctness

- **Primary correctness rule.** The existing frozen normalized exact-match rule remains primary:
  lowercase -> strip -> delete `string.punctuation` -> collapse whitespace -> exact equality with the
  normalized GQA ground truth (`860f77b:docs/gqa_pilot_spec.md` section 7;
  `results/3b_7b_comparison/trajectories/TRAJECTORY_VALIDATION.md`).
- **No retrospective change.** It must not be altered retrospectively. No existing `is_correct`
  label, event or derived table may be relabelled.
- **Later semantic analysis.** A secondary semantic sensitivity analysis may be added later, but only
  under a separate protocol frozen before it is applied. It must be reported beside the frozen
  exact-match results and must never replace them.

## 2. 7B response-format confound

Existing evidence:

- All 74 7B answers with 5 or more non-special tokens are exact-match incorrect
  (`results/3b_7b_comparison/descriptive/descriptive_summary.md`, exact-match correctness by answer
  length).
- 15 of the 19 7B C->W events end in a 5+ token response; for 3B it is 0 of 17
  (`phase2c_prefailure/PHASE2C_VALIDATION.md` "Counts"; `phase2d_warning/PHASE2D_METHODS.md`
  section 13).
- Several documented 7B failure responses are sentence-like and visibly contain or restate the
  ground-truth answer string or concept. This observation is descriptive and is not a semantic
  relabelling. The following rows of `phase2b_events/failure_transition_registry.csv` are examples
  (`generated_answer_from` -> `generated_answer_to`, ground truth):
  - `7b/blur/2401001/14289605/clean->mild`: `Yes` -> `Yes, there is a white airplane in the picture.` (gt `yes`)
  - `7b/blur/2334989/11156376/clean->mild`: `Skiing` -> `The man is skiing.` (gt `skiing`)
  - `7b/jpeg/2332903/06318632/medium->severe`: `White` -> `The scarf is white.` (gt `white`)
- Not every 7B failure is of this kind. The same registry contains
  `7b/blur/2332903/06318632/mild->medium`: `White` -> `The scarf is yellow.` (gt `white`), and short
  7B failures such as `Tongs` -> `Grill`.

Boundary:

- Until a separately frozen secondary semantic evaluation is completed, current 7B results must be
  described as using an **"exact-match / response-format-sensitive failure target"**. Use the frozen
  caveat sentence: "Under the frozen exact-match protocol, most 7B failure events coincide with a
  transition to a 5+ token response." (`PHASE2D_METHODS.md` section 13).
- Do **not** state that every long 7B answer is semantically correct.
- Do **not** change labels.
- Do **not** calculate or report a "corrected" accuracy.

## 3. Repetition-penalty / EOS mechanism

Facts from the repository:

- **The penalty is inherited.** The frozen generation configuration does not pass
  `repetition_penalty`, so the checkpoint's `repetition_penalty = 1.05` is active in every run
  (`docs/model_selection.md`, "Inherited generation parameters").
- **It acts on prompt tokens.** The penalty set is the prompt `input_ids` plus previously generated
  ids (`origin/kushal-token-diagnostics:docs/token_diagnostics.md`, "processed" bullet,
  `in_repetition_penalty_token_set`).
- **EOS is in that set.** Stored token-diagnostics evidence establishes that `<|im_end|>`
  (id 151645), one of the checkpoint's `eos_token_id` values (`docs/model_selection.md`), is already
  present in the repetition-penalty sequence before generation continues. At step 1 in the records
  cited below, only the first answer token has been generated, and `<|im_end|>` is already marked
  `in_repetition_penalty_token_set = true`. Its membership must therefore originate from the
  pre-generation prompt/input sequence. The exact expanded chat-template text itself is not
  committed. Consequently, EOS can be penalized by the inherited repetition-penalty processor during
  decoding.
- **The penalty rule.** The processed scores are the raw logits with the Transformers
  repetition-penalty rule applied: positive values divided by 1.05, negative values multiplied by
  1.05. This is enforced bitwise by the token-diagnostics run
  (`origin/kushal-token-diagnostics:docs/token_diagnostics.md`, "Hard gates", Processed).
- **Decoding uses processed scores.** Under greedy decoding the generated token is the argmax of the
  processed scores (`docs/uncertainty_metrics.md`, "Greedy-decoding consistency check").

Existing token diagnostics show conditions where the raw logits rank EOS first but the processed
scores select another token, so generation continues. Values below are copied from stored fields
(step 1, i.e. after the first answer token "Yes"), branch `origin/kushal-token-diagnostics`:

| result JSON | raw top-1 (logit, probability) | processed top-1 | processed `<|im_end|>` (score, in penalty set) | final answer |
|---|---|---|---|---|
| `results/token_diagnostics/qwen2_5_vl_7b/blur_pilot/mild/2370567_16246462.json` | `<|im_end|>` (29.375, 0.5988) | `,` (28.0) | 27.976, true | `Yes, there are bikes in the picture.` |
| `results/token_diagnostics/qwen2_5_vl_7b/blur_pilot/mild/2401001_14289605.json` | `<|im_end|>` (29.75, 0.3909) | `,` (29.5) | 28.333, true | `Yes, there is a white airplane in the picture.` |

This mechanism can contribute to verbose 7B answers and therefore to 7B exact-match failures.

Wording and handling rules:

- It is a **decoding-policy mechanism** of the frozen generation configuration. It does **not** mean
  the original inference was implemented incorrectly. The frozen production results remain valid
  results for the frozen generation configuration, and they were reproduced bit-for-bit
  (`origin/kushal-token-diagnostics:docs/token_diagnostics_results.md` section 6).
- Raw uncertainty quantities (from `outputs.logits`) and processed decoding quantities (from
  `outputs.scores`) must remain distinct and must never be substituted for one another
  (`docs/uncertainty_metrics.md`; `token_diagnostics_results.md` section 10).
- The answer-level uncertainty signals exclude special-token steps, so the EOS / continue decision
  itself is not part of the five frozen signals (`docs/uncertainty_metrics.md`).
- How often this happens across the 520 conditions is **not** frozen here. Any count, flag or
  sensitivity analysis needs its own pre-specified protocol (a later checkpoint).
- No `repetition_penalty = 1.0` counterfactual inference is run in this checkpoint. Any such run
  would be a new, separately pre-registered experiment. It would not replace the frozen results.

## 4. 3B versus 7B interpretation

Until the 7B target issue (sections 2-3) is addressed under a frozen protocol:

| allowed | not allowed |
|---|---|
| compare generation behaviour (answer length, format) | "7B is less robust" |
| compare exact-match outcomes descriptively | "3B is better" |
| compare token-level and format behaviour | "uncertainty works better for smaller models" |
| report existing Phase-2D statistics with their caveats (different eligible populations, prevalences, clean-reference sizes and failure composition; `PHASE2D_METHODS.md` section 9, `THRESHOLD_METHODS.md` section 14) | any model-size causal conclusion; any ranking of warning quality across models |

The existing paired P1 AUROC differences (7B - 3B) all have intervals that include 0
(`PHASE2D_RESULTS.md` section G.1). The two models are evaluated on different eligible rows.

## 5. Static difficulty versus degradation (OPEN)

Existing evidence, on identical 3B mild + medium rows:

- raw current-stage metrics: AUROC 0.781 to 0.822 (`PHASE2D_RESULTS.md` section C, S4);
- delta-from-clean metrics: AUROC 0.648 to 0.708 (`PHASE2D_RESULTS.md` section D, S2);
- the clean-stage signal alone, which is identical across the four families of a sample, already
  ranks later failures above non-failures (`PHASE2D_RESULTS.md` section F.1, F1-clean).

It is therefore **not established** whether the useful signal reflects:

- A. corruption-induced degradation,
- B. stable sample difficulty, or
- C. a combination.

No statement may say that "uncertainty tracks degradation" until the dedicated corrective analysis
(RQ2) has been run under a protocol frozen beforehand. That analysis is not run in this checkpoint.

## 6. Oracle eligibility

- The primary population contains only currently exact-match-correct states. W->W and W->C are
  excluded (`PHASE2D_METHODS.md` section 3).
- Determining that eligibility requires the ground truth (`PHASE2D_METHODS.md` section 17).
- The analysis therefore estimates a conditional scientific discrimination quantity. It is **not**
  the behaviour of a deployable online alarm, which cannot know current correctness. Any future
  label-free population analysis must be specified separately.

## 7. Sample selection and generalization boundary

Repository-supported selection history:

1. **Seeded candidate generation.** Two batches of 40 candidates each, using a streaming shuffle
   (seed 42, then seed 123, `buffer_size=10000`) of GQA val-balanced instructions, with one question
   per unique image and batch 2 excluding batch-1 images (`db5dc87:scripts/prepare_gqa_pilot.py`,
   `db5dc87:scripts/prepare_gqa_batch2.py`).
2. **Manual screening.** Candidates were screened for quality and corruption suitability, with
   per-candidate keep/reject decisions and notes (`db5dc87:data/pilot/gqa_candidate_review_batch1.csv`,
   `db5dc87:data/pilot/gqa_candidate_review_batch2.csv`; criteria in
   `860f77b:docs/gqa_pilot_spec.md` section 4). The criteria include suitability for the planned
   corruptions. One recorded rejection excludes a small-detail item because degradation "could erase
   it quickly".
3. **Final manual selection.** The 20 final samples were chosen manually from the kept candidates via
   an HTML selection page with no recorded selection criterion
   (`db5dc87:scripts/create_final_selection_page.py`, "select exactly 20").
4. **Timing.** The selection was frozen before model inference according to repository chronology:
   the frozen manifest and spec are in commit `860f77b` (17 Sep 2026); the first model smoke test is
   commit `b6a12a0` (18 Sep 2026). The spec states that samples were not selected by model
   correctness (`gqa_pilot_spec.md` section 8). Informal exposure cannot be excluded beyond this
   chronology.
5. **Darkness not screened for.** Darkness was not among the corruptions listed for the
   compatibility screening (`gqa_pilot_spec.md` section 5: blur, noise, JPEG, downsampling).

Boundary:

- The 20 samples must **not** be described as a uniformly random sample of GQA.
- All claims apply to this controlled pilot.

## 8. Token-diagnostics boundary

**Classification:** exploratory / diagnostic / hypothesis-generating. The rerun itself is data
acquisition only (`origin/kushal-token-diagnostics:docs/token_diagnostics_results.md` section 13).

Justified uses:

- understanding raw versus processed decoding (repetition penalty);
- characterizing candidate competition at each generated step;
- EOS / continuation mechanisms (section 3);
- separating lexical or surface-form competition (for example capitalization variants) from semantic
  candidate competition;
- explaining confident failures and mismatches between uncertainty and correctness.

Prohibited:

- Blind feature mining across many token diagnostics (margins, top-k masses, candidate identities,
  raw/processed variants) followed by presenting the best-performing feature as confirmatory evidence
  on this same small pilot (9 positive sample clusters per model; `PHASE2D_METHODS.md` section 11).
- Any token-diagnostic signal evaluated for warning performance must be pre-specified, labelled
  exploratory, and cannot replace the frozen five-metric primary analysis.

## 9. Threshold boundary

- The existing q90/q95 clean-reference thresholds (`phase2d_thresholds/THRESHOLD_METHODS.md`,
  `THRESHOLD_RESULTS.md`) are a **pre-specified sensitivity / descriptive operating-point analysis**,
  as their protocol states.
- They are **not** a calibrated production threshold, **not** an optimized detector and **not** a
  deployed warning rule.
- The clean references are tiny: **3B n = 17, 7B n = 14** unique clean exact-match-correct
  observations. q95 lies between the second-largest reference value and the maximum
  (`THRESHOLD_METHODS.md` section 7).
- Clean-stage rows are evaluated in-sample (`THRESHOLD_METHODS.md` section 8). Only mild + medium
  counts are free of the reference construction.
- The protocol was frozen after the threshold-free Phase-2D results were known (commit `4cd57e2`
  follows `813296e`). Its general form was named earlier in `PHASE2D_METHODS.md` section 14.

## 10. Terminology freeze

Preferred:

- next-stage failure discrimination
- one-step-ahead failure discrimination
- candidate early-warning signal
- token-level uncertainty signal
- exact-match failure (for 7B: exact-match / response-format-sensitive failure target)
- controlled pilot; pre-specified analysis within an exploratory pilot

Use cautiously, or avoid unless explicitly qualified (for example as a future aim, or negated):

- predicts failure
- reliability estimator
- early-warning system
- calibrated confidence ("confidence" alone: prefer "token probability")
- deployable threshold

Not supported by current evidence (section 4 and `RESEARCH_QUESTIONS_AND_ESTIMANDS.md` section 8):

- deployable early-warning system; general VLM reliability estimator
- production or universal threshold
- "uncertainty tracks degradation" (open until RQ2)
- "7B is less robust"; "3B is better"; model-size conclusions

"Failure" means an exact-match C->W transition unless a later frozen protocol defines otherwise.

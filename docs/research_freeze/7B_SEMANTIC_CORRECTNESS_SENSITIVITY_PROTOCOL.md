# 7B semantic-correctness sensitivity protocol

Methods version: `7b-semantic-correctness-sensitivity-v1`.

**Status: Protocol drafted before semantic relabelling and before any
semantic-correctness warning analysis. The protocol-freeze point is the commit
that first contains this document. No semantic label, review packet, or
semantic-warning result may be created before that commit.**

- Exact match remains the primary correctness definition of this project.
- Semantic correctness, as defined here, is a secondary sensitivity definition.
- This draft precedes all semantic labelling: when it was written, no semantic
  label existed, no review packet had been generated, no 7B answer had been
  reviewed for this protocol, and no semantic-warning result had been
  calculated.
- Every later checkpoint (section 22) takes place only after the protocol-only
  freeze commit.

Branch of origin: `kushal-7b-semantic-sensitivity`, created from
`origin/kushal-rq2-analysis` at `ae4d407e2da29cc3c87ef6ac19f8d64319c2c429`.
Governing documents: `docs/research_freeze/RESEARCH_QUESTIONS_AND_ESTIMANDS.md`,
`docs/research_freeze/INTERPRETATION_BOUNDARIES.md` (section 1, "Later semantic
analysis", and section 2, "7B response-format confound").

## 1. Descriptive versus confirmatory status

**This is a pre-specified sensitivity analysis within an exploratory pilot.** It
is not independent confirmatory validation.

- This protocol is frozen by its first commit, which precedes any semantic
  label and any semantic-warning result. The draft was written before any of
  them existed.
- The motivation for the analysis comes from **already-observed** 7B
  sentence-style exact-match failures (`INTERPRETATION_BOUNDARIES.md` section 2;
  `phase2d_warning/PHASE2D_METHODS.md` section 13: 15 of 19 7B C->W events end in
  a 5+ token response, versus 0 of 17 for 3B). The analysis is therefore
  **corrective / sensitivity analysis**, not a test of a hypothesis formed
  independently of the data.
- Pre-specification protects the labelling rubric, the target definition, the
  ambiguity handling and the reporting rules from being chosen after the semantic
  labels or warning results are seen. It does not make the pilot confirmatory.

## 2. Purpose and question

Sensitivity question:

> How much of the observed 7B exact-match failure structure, and any associated
> one-step uncertainty discrimination, remains when correctness is evaluated with
> a pre-defined secondary semantic-correctness judgement rather than the primary
> exact-match rule?

This analysis is **not**:

- a correction of the original results;
- a replacement for exact match;
- evidence that 7B is reliable or unreliable;
- a model-size comparison;
- confirmatory evidence.

All frozen exact-match labels, events, opportunity tables and Phase-2D results
remain unchanged and remain the primary results. Semantic results are always
reported beside them, never instead of them.

## 3. Scope

- Model: `Qwen/Qwen2.5-VL-7B-Instruct`, revision
  `cc594898137f460bfe9f0759e9844b3ce807cfb5`, production run of Slurm job 4395167
  (`results/3b_7b_comparison/PAIRING_VALIDATION.md`). **7B only.**
- Generated answers: the stored production answers. **No new inference** is
  required or permitted for this protocol.
- Predictors: the five frozen raw current-stage uncertainty metrics, unchanged.
- No token-diagnostic data is used anywhere in this protocol.
- The repetition-penalty / EOS mechanism is out of scope (section 20).

## 4. Pinned inputs

Future code under this protocol must verify the SHA-256 of the LF bytes of each
input below and stop on any difference.

| file | role | SHA-256 (LF bytes) |
|---|---|---|
| `results/3b_7b_comparison/paired_conditions.csv` | condition-level source (260 unique conditions, `model_7b_*` columns) | `d82d04b28a84e07266c5e88073f2add7300170de13b2899bc2d253a1bb884367` |
| `results/3b_7b_comparison/trajectories/trajectory_long.csv` | trajectory representation (clean reused by 4 families) | `fcb64c5e7f5e1ab7f120f53860d4d883fc4a1a6b686b385c1b712e63e439c227` |
| `results/3b_7b_comparison/phase2c_prefailure/one_step_opportunities.csv` | frozen exact-match one-step target (7B C->W events) | `62e2d507d9f59c73b75ddd6d3ed3ac9910c8e17bce643dd0c5138ba681707696` |
| `results/3b_7b_comparison/phase2d_warning/signal_performance.csv` | frozen exact-match Phase-2D point estimates (context, S5) | `55134c8e1837869e8e9b55594c5bec0ea4977e1b42ef3af1dd5e99c2ae517f79` |
| `results/3b_7b_comparison/phase2d_warning/cluster_bootstrap_intervals.csv` | frozen exact-match Phase-2D intervals (context, S5) | `57ed57c38a071d485da9586de2be40c54b27010899eba28240176591ba97e9bf` |
| `results/3b_7b_comparison/phase2d_warning/evaluation_config.json` | frozen Phase-2D configuration | `96309abd5f500386c35389c2044e0ae15bb747c6c5d449004f2b15115f246427` |
| `scripts/evaluate_3b_7b_early_warning.py` | Phase-2D statistics functions to be reused | `086d1a4ef258d2c7c6821a2b0b9eeeaf25b67290944671166bdfa6436d5d5826` |
| `scripts/analyze_blur_trajectories.py` | frozen `normalize_answer` | `d3a2d01eb3b07d96f59e0d25e771577db4681188bd903d9a314b45cf9cca7d2d` |
| `data/pilot/jpeg_manifest.csv` | clean-image identity (`source_sha256`) | `413b4fddff4f165e8685f4cddd8fe6c42eeda6393c3217d5c5f2772014b51569` |

## 5. Unit of semantic review

### 5.1 Condition level, not trajectory level

The semantic label is assigned to **unique 7B source conditions**. There are 260:
20 clean, 60 blur, 60 darkness, 60 Gaussian noise and 60 JPEG
(`PAIRING_VALIDATION.md`, "Condition counts"). The condition identity is the
frozen `condition_key` = `family/severity/image_id/question_id`.

In `trajectory_long.csv` each clean condition appears four times, once per
family trajectory (`TRAJECTORY_VALIDATION.md`, "Clean-baseline reuse"). Those
copies are **not** reviewed separately. Each condition receives exactly one
semantic label, which is propagated deterministically to every trajectory row
whose `source_condition_key` equals that `condition_key`.

### 5.2 Deduplication of review items

Review items are deduplicated by the key

    (image_id, question_id, generated_answer)

where `generated_answer` is the stored `model_7b_generated_answer` string,
compared exactly (no normalization, no case folding, no whitespace trimming).
One review item is adjudicated once, and its final label is mapped back to every
condition sharing that key.

Schema verification at protocol-drafting time (structural only; no answer text
was printed or read):

- `paired_conditions.csv` has 260 rows with 260 unique `condition_key` values.
- There are 20 distinct `(image_id, question_id)` pairs and 20 distinct
  `image_id` values (one question per image).
- Every `(image_id, question_id)` pair has exactly one distinct `question` and
  exactly one distinct `ground_truth` across all its conditions (also enforced
  by the pairing builder: "Frozen-metadata mismatches: 0").
- No 7B generated answer is empty, and none contains a line break
  (`PAIRING_VALIDATION.md`).

Consequences, which future code must also verify as hard gates:

- all conditions mapped to one review item share the same image, question,
  ground truth and generated-answer text;
- because exact-match correctness is a deterministic function of the answer and
  the ground truth, all conditions mapped to one review item share the same
  exact-match status;
- the clean image shown for a review item is unambiguous (one clean image per
  `image_id`).

Two answers that differ only by case, punctuation or whitespace are distinct
review items under this key. That is conservative and harmless: such answers can
be judged consistently, and it avoids any normalization decision inside the
deduplication step.

## 6. Exact-match-correct conditions

Any 7B condition that is exact-match correct under the frozen normalization
(`model_7b_is_correct = True`; lowercase, strip, delete `string.punctuation`,
collapse whitespace, exact equality) is **automatically semantic CORRECT** with
`semantic_label_source = EXACT_MATCH_AUTOMATIC`. It is not reviewed.

Reason: the secondary semantic criterion is deliberately broader than, never
narrower than, the frozen exact-match criterion.

The human review pool therefore consists only of the deduplicated review items
of exact-match-incorrect 7B conditions. Reviewers are **not** told that items
were selected because they are exact-match incorrect, and no exact-match field
appears in the review packet (section 10).

## 7. Semantic label set

Each review item receives exactly one of three labels.

**CORRECT.** The response answers the question with the same meaning as the
frozen ground-truth answer in ordinary language. Wording or response-format
variation that does not alter the answer is allowed.

**INCORRECT.** The response contradicts the ground truth; gives a different
requested entity, attribute, relation, count or polarity; contains the
ground-truth word but uses it in a proposition that does not answer the question
correctly; or does not commit to an answer.

**AMBIGUOUS.** The response cannot be judged confidently from the question,
clean image, ground truth and response because of genuine semantic, annotation
or granularity ambiguity.

AMBIGUOUS must **not** be used merely because a response is verbose, a full
sentence, grammatical, sentence-style, or contains extra harmless wording.

The reference for correctness is always the frozen ground truth. The clean image
is shown only to help interpret references and granularity (for example, what
"it" refers to, or whether a word names the same object as the ground truth). A
rater's belief that the ground truth itself is wrong does not make a different
answer CORRECT. Such a belief is recorded with the `gt_concern` flag
(section 11), not by changing the label.

## 8. Semantic rubric

These rules are domain-general and were written before any review item exists.
All examples are synthetic; none is a pilot response.

**A. Sentence expansion.** A full sentence that asserts the ground-truth answer
for the requested property is CORRECT if the added proposition does not
introduce a contradiction.
Example: Q "What color is the umbrella?", GT `red`, response
"The umbrella is red." -> CORRECT (`FORMAT_EXPANSION`).

**B. Synonyms.** Accept a genuine synonym that names the same concept in the
context of the question.
Example: GT `sofa`, response "couch" -> CORRECT (`SYNONYM`).

**C. Morphology.** Singular/plural, articles, possessives, tense and other
harmless grammatical variation are accepted when the meaning is preserved.
Example: GT `bicycle`, response "bicycles" for "What vehicle is parked here?"
-> CORRECT (`GRAMMATICAL_VARIANT`), unless the question asks about number.

**D. Yes/no.** The response must preserve the requested polarity, and the
proposition it states must answer the question consistently.
Examples: Q "Are there any cups?", GT `yes`, response "Yes, there are cups on the
table." -> CORRECT. GT `no`, response "There are no cups." -> CORRECT. GT `yes`,
response "No, there are plates." -> INCORRECT (`WRONG_POLARITY`). GT `yes`,
response "Yes, but there are no cups." -> INCORRECT
(`CONTRADICTORY_EXTRA_CONTENT`).

**E. Counts.** The numerical answer must be preserved. Numerals and number words
are equivalent ("2" and "two"). A different count is INCORRECT even if all other
words match.
Example: GT `3`, response "There are two dogs." -> INCORRECT (`WRONG_COUNT`).

**F. Colours and attributes.** The requested attribute must agree semantically
with the ground truth. A different attribute value is INCORRECT. A
near-equivalent colour or attribute term is CORRECT only when, in ordinary use,
it names the same value; when that is genuinely unclear, use AMBIGUOUS
(`AMBIGUOUS_GRANULARITY`).

**G. Relations and spatial answers.** The requested relation must be equivalent,
not merely related. "left" versus "right", "on" versus "under", or "in front of"
versus "behind" are different answers.
Example: GT `left`, response "It is on the left side." -> CORRECT. GT `left`,
response "It is next to the plate." -> INCORRECT (`WRONG_RELATION`).

**H. Object and entity classes; granularity.** A synonym may be accepted
(rule B). Hypernym or hyponym substitutions are treated conservatively:

> Accept a granularity change only when, in context, it is an ordinary
> equivalent answer to the question and does not lose a distinction that the
> question explicitly asks for.

If the distinction is genuinely uncertain, use AMBIGUOUS
(`AMBIGUOUS_GRANULARITY`) rather than forcing CORRECT or INCORRECT.
Examples: Q "What animal is this?", GT `dog`, response "a puppy" -> CORRECT
(`ACCEPTABLE_GRANULARITY`) if nothing in the question distinguishes age;
Q "Which kind of fruit is on the plate?", GT `apple`, response "fruit" ->
INCORRECT (`UNACCEPTABLE_GRANULARITY`), because the question asks for the kind.

**I. Extra information.** Additional wording is allowed only when it does not
contradict or materially change the requested answer. Extra content that does
not bear on the requested answer is disregarded and is not fact-checked against
the image. Extra content that bears on the requested answer and contradicts or
changes it makes the response INCORRECT (`CONTRADICTORY_EXTRA_CONTENT`).

**J. Ground-truth string occurrence.** **The mere presence of the ground-truth
token or concept inside a response is never by itself sufficient for CORRECT.**
The response must assert the ground-truth answer as the answer to the question
that was asked.
Examples: Q "What is the man holding?", GT `umbrella`, response "The man is
standing next to an umbrella." -> INCORRECT (`WRONG_RELATION`). Q "What color is
the car?", GT `white`, response "The car is not white." -> INCORRECT
(`WRONG_ENTITY_OR_ATTRIBUTE`). Q "What color is the cup?", GT `white`, response
"The white plate holds a blue cup." -> INCORRECT.

**K. No committed answer.** A response that offers several alternative answers
("red or blue"), hedges without committing, refuses, describes something else,
or is an incomplete sentence that stops before stating the requested answer, is
INCORRECT (`NO_COMMITTED_ANSWER`). An incomplete sentence that has already fully
asserted the requested answer before it stops is judged on what it asserts.

**L. Case, punctuation and spacing.** These never change the label.

**M. Consistency.** A rater applies these rules identically to every item and
does not use the label distribution, item order or any other item to decide an
item. The rubric must not be changed after any independent label or any
disagreement has been seen.

## 9. Reason codes

Each label is accompanied by exactly one reason code from the group belonging to
that label. Reason codes are descriptive; they record why a rater chose a label
and never determine correctness mechanically. A reason code from another label's
group is a validation error.

| label | reason code | use |
|---|---|---|
| CORRECT | `SEMANTIC_EQUIVALENT` | different wording, same answer (for example a number word for a numeral) |
| CORRECT | `FORMAT_EXPANSION` | sentence or phrase around the correct answer (rule A, D) |
| CORRECT | `SYNONYM` | genuine synonym (rule B) |
| CORRECT | `GRAMMATICAL_VARIANT` | morphology, articles, number where not asked (rule C) |
| CORRECT | `ACCEPTABLE_GRANULARITY` | granularity change permitted by rule H |
| INCORRECT | `WRONG_ENTITY_OR_ATTRIBUTE` | different object, class or attribute value |
| INCORRECT | `WRONG_RELATION` | different relation or spatial answer, or the GT term in a different proposition (rules G, J) |
| INCORRECT | `WRONG_COUNT` | different count (rule E) |
| INCORRECT | `WRONG_POLARITY` | yes/no polarity reversed (rule D) |
| INCORRECT | `UNACCEPTABLE_GRANULARITY` | granularity change loses a requested distinction (rule H) |
| INCORRECT | `CONTRADICTORY_EXTRA_CONTENT` | extra content contradicts or changes the answer (rule I) |
| INCORRECT | `NO_COMMITTED_ANSWER` | multiple alternatives, hedge, refusal, non-answer, stops before the answer (rule K) |
| INCORRECT | `OTHER_INCORRECT` | incorrect for another reason; the rater writes a short note |
| AMBIGUOUS | `AMBIGUOUS_GRANULARITY` | equivalence of granularity genuinely uncertain (rules F, H) |
| AMBIGUOUS | `AMBIGUOUS_GROUND_TRUTH` | the ground truth admits several readings, so equivalence cannot be decided |
| AMBIGUOUS | `GENUINELY_AMBIGUOUS` | other genuine semantic ambiguity; the rater writes a short note |
| AMBIGUOUS | `UNRESOLVED_RATER_DISAGREEMENT` | consensus only: the raters could not reach a label consensus (section 11); never assigned by an individual rater |

Compared with the initial suggestion, `WRONG_RELATION`,
`UNACCEPTABLE_GRANULARITY` and `NO_COMMITTED_ANSWER` were added, and ambiguity
was split into granularity and ground-truth sources, so that rubric rules G, H, J
and K each have a matching code. `UNRESOLVED_RATER_DISAGREEMENT` is reserved for
the final consensus field and is invalid in an individual rater file.

## 10. Blinded review packet

### 10.1 Fields shown to raters

Each review item exposes only:

- `review_item_id` (opaque, section 12);
- the clean image of the sample;
- the question;
- the frozen ground-truth answer;
- the raw stored 7B generated answer.

### 10.2 Fields never shown to raters

Model uncertainty metrics; exact-match correctness or normalized strings;
corruption family; corruption type; severity; current or next stage; transition
type; failure or recovery status; token count or answer-length bucket; the number
of conditions mapped to the item; any 3B answer; any Phase-2C or Phase-2D value;
any token diagnostic; the condition keys.

Reason: the semantic judgement must be insulated, as far as practical, from
warning-performance outcomes and from the response-format hypothesis.

### 10.3 Clean image

The clean image is used for all items because corruption changes what the model
can see, not the semantics of the scene or the ground truth.

The clean images are not committed to the repository (project policy;
`docs/qwen2_5_vl_7b_inference.md`, "Input integrity"). Their canonical identity
is frozen in the pinned `data/pilot/jpeg_manifest.csv`, which has three rows
(mild, medium, severe) per `(image_id, question_id)`, each carrying the clean
source's `source_image_path` (of the form
`data/pilot/final_images/<image_id>.jpg`) and `source_sha256`.

The packet generator must resolve clean images deterministically:

1. **Manifest consistency.** For each `(image_id, question_id)`, the three
   manifest rows must have exactly one distinct `source_image_path` and exactly
   one distinct `source_sha256`. Conflicting paths or hashes are a hard failure.
   That single `source_image_path` is the canonical identity of the clean image.
2. **External root.** The clean-image root directory is an explicit
   command-line argument. It may be a different location from the manifest's
   repository-relative path.
3. **Resolution rule.** The candidates for a canonical clean image are all
   regular files anywhere under the external root (recursive search) whose file
   name equals the basename of `source_image_path`, compared case-insensitively
   so that case variants are also caught.
4. **Exactly one candidate.** Zero candidates is a hard failure. More than one
   candidate is a hard failure. The generator never picks the first match or
   applies any other heuristic choice.
5. **Hash gate.** The raw SHA-256 of the single resolved file must equal the
   frozen `source_sha256`; otherwise hard failure.
6. **No substitution.** A corrupted image is never substituted for a clean
   image, and no image is re-encoded or resized on disk.

The generator records, for every sample, the canonical `source_image_path`, the
resolved path relative to the external root, and the verified SHA-256. The packet with images
is a review artefact and is not committed. The text part of the packet and the
image hashes are committed (section 22).

### 10.4 Known limits of blinding

- Raters see that the answer text is not identical to the ground truth for every
  item, so they may infer that items are not exact string matches. This cannot be
  hidden without adding decoy items, which this protocol does not use.
- Sentence-style answers are visible as such. Blinding hides the response-format
  hypothesis's labels and outcomes, not the format itself.
- The repository's committed tables contain the answers and their conditions,
  and the mapping is reproducible from committed data. Blinding is therefore
  procedural: during the independent pass raters must not open repository result
  files, the mapping file or the trajectory tables.
- Some 7B responses are quoted in committed documents
  (`INTERPRETATION_BOUNDARIES.md` section 2). Raters record recognition with the
  `recognized_from_prior_documents` flag (section 11).

## 11. Rater workflow

- Two independent human raters, **Rater A** and **Rater B**. No LLM, automated
  judge or pre-filled suggestion is used at any stage.
- Each rater receives the same packet in the same randomized order and records,
  for every review item:
  - `semantic_label`: CORRECT, INCORRECT or AMBIGUOUS;
  - `reason_code`: one code from section 9 matching the label;
  - `gt_concern`: True if the rater thinks the ground truth may be wrong
    (descriptive only; never changes the label);
  - `recognized_from_prior_documents`: True if the rater recognizes the response
    from a project document;
  - `note`: free text (required for `OTHER_INCORRECT` and `GENUINELY_AMBIGUOUS`).
- Raters work independently and do not see or discuss each other's labels during
  the independent pass.
- Each rater file is complete (every item labelled once, valid codes) before it
  is locked. Both files are hashed and committed **before** any consensus
  discussion. Locked independent labels are never edited.
- Consensus produces, for every human-reviewed item, exactly one final
  `consensus_label` and exactly one final `consensus_reason_code`:
  1. **Labels and reason codes both agree:** the label and the reason code are
     carried forward automatically.
  2. **Labels agree, reason codes differ:** the label is already fixed by the
     agreement and is not reopened. The consensus discussion resolves only one
     final reason code, chosen from the allowed codes for that label.
  3. **Labels disagree and consensus is reached:** the two raters hold a
     consensus adjudication using only the information in section 10.1 and this
     rubric. It produces exactly one final label and exactly one allowed reason
     code for that label.
  4. **Labels disagree and consensus is not reached:** final label = AMBIGUOUS,
     `semantic_label_source = UNRESOLVED_AMBIGUOUS`, `consensus_reason_code =
     UNRESOLVED_RATER_DISAGREEMENT`.
- A reason-code disagreement never changes an already-agreed semantic label.
- The locked Rater A and Rater B files are never edited. Consensus results are
  written to a separate consensus file that records, per item, both independent
  labels and reason codes, the `consensus_label`, the `consensus_reason_code`
  and the resolution path (1-4 above).
- The rubric is not changed after viewing disagreements. Rubric problems found
  during consensus are recorded as notes for a possible later protocol version;
  they do not change labels under v1.

## 12. Deterministic review ordering

The future packet generator (Checkpoint 18B) must:

1. construct the eligible review-item table: the deduplicated
   `(image_id, question_id, generated_answer)` keys of all exact-match-incorrect
   7B conditions in `paired_conditions.csv`;
2. sort it by the canonical stable key `(image_id, question_id,
   generated_answer)`, compared as Python strings (Unicode code-point order);
3. compute `perm = numpy.random.Generator(numpy.random.PCG64(20261004)).permutation(n)`,
   where `n` is the number of review items, and place canonical item `perm[j]`
   at review position `j`;
4. assign opaque IDs `SR001`, `SR002`, ... in review-position order; the ID
   encodes nothing about the item;
5. write a mapping file from `review_item_id` to the canonical key and to the
   sorted list of mapped `condition_key` values. The mapping is kept out of the
   raters' materials until both independent files are locked.

Seed: **20261004**. Both raters receive the same order. The generator records the
SHA-256 of the permutation and of every output, and provides a `--check` mode
that regenerates every output byte-identically.

## 13. Agreement reporting

Inter-rater agreement statistics are calculated only over the deduplicated
human-review items corresponding to exact-match-incorrect conditions. They do
**not** include the exact-match-correct conditions labelled automatically, and
they do not count all 260 conditions as separate observations. Agreement
therefore describes the human adjudication subset only.

Reported for the independent pass, **before** consensus, at review-item level:

- number of independently reviewed items;
- exact label agreement count and proportion;
- the 3 x 3 confusion table (Rater A rows x Rater B columns, in the order
  CORRECT, INCORRECT, AMBIGUOUS);
- Cohen's kappa (unweighted): kappa = (p_o - p_e) / (1 - p_e), with p_e from the
  product of the two raters' marginal proportions; reported as "not defined" if
  p_e = 1;
- reason-code agreement count among items with agreeing labels (descriptive);
- number of items requiring consensus discussion;
- number of items finally unresolved (AMBIGUOUS by `UNRESOLVED_AMBIGUOUS`).

Kappa is descriptive context only. Because label prevalence may be highly
imbalanced, kappa must not be interpreted alone; it is always shown with the
raw agreement proportion and the confusion table. No p-value is computed.

## 14. Condition-level semantic dataset

After consensus (Checkpoint 18D), a condition-level secondary label table is
built for all 260 7B conditions, with at least:

| column | content |
|---|---|
| `condition_key` | frozen source condition key |
| `image_id`, `question_id` | as stored (strings) |
| `exact_match_is_correct` | the frozen `model_7b_is_correct`, copied unchanged |
| `semantic_correctness_status` | CORRECT, INCORRECT or AMBIGUOUS |
| `semantic_label_source` | `EXACT_MATCH_AUTOMATIC`, `HUMAN_CONSENSUS` or `UNRESOLVED_AMBIGUOUS` |
| `review_item_id` | empty for `EXACT_MATCH_AUTOMATIC` |
| `consensus_reason_code` | the item's final reason code (section 11); empty for `EXACT_MATCH_AUTOMATIC` |

- `HUMAN_CONSENSUS` covers labels on which the raters agreed or reached
  consensus, including an agreed AMBIGUOUS.
- The original exact-match column is never overwritten. Exact-match and semantic
  correctness coexist.
- Gates: 260 rows; every exact-match-correct condition is CORRECT with source
  `EXACT_MATCH_AUTOMATIC`; every exact-match-incorrect condition has exactly one
  review item; conditions sharing a review item share its label.

## 15. Semantic one-step target and ambiguity handling

The semantic target mirrors the frozen exact-match one-step target
(`PHASE2C_VALIDATION.md`, "Definitions"; `PHASE2D_METHODS.md` section 3), with
semantic status in place of exact-match status. Within each 7B family
trajectory (clean -> mild -> medium -> severe), using the propagated
condition-level semantic labels:

| FROM status | TO status | treatment |
|---|---|---|
| CORRECT | INCORRECT | positive (semantic C->W) |
| CORRECT | CORRECT | negative (semantic C->C) |
| INCORRECT | any | excluded (not currently correct) |
| AMBIGUOUS | any | excluded; counted as ambiguity-excluded |
| CORRECT | AMBIGUOUS | excluded; counted as ambiguity-excluded |

- FROM stages: clean, mild, medium. Severe is never a FROM stage.
- AMBIGUOUS is never coerced to CORRECT or INCORRECT.
- Counts of ambiguity-excluded transitions are reported by family, by FROM stage
  and by which end is AMBIGUOUS.
- The resulting population reports n, positive, negative, eligible clusters and
  positive clusters. The support rule (section 17) is applied **after**
  exclusion.
- This ambiguity treatment is fixed by this protocol and is not changed after
  support or results are seen.

## 16. Pre-specified analyses

The analysis names S1-S5 below belong to this protocol only. They are unrelated
to the Phase-2D plan identifiers S1-S5 in `PHASE2D_METHODS.md` section 12. The
frozen exact-match comparator is referred to as **Phase-2D P1 (7B)**.

### S1: semantic relabelling audit (descriptive)

- 7B conditions in total (260); exact-match-correct conditions labelled
  automatically; exact-match-incorrect conditions; number of review items after
  deduplication.
- Final label counts (CORRECT / INCORRECT / AMBIGUOUS) at review-item level and
  at condition level, and by `semantic_label_source`.
- Reason-code counts, using the final `consensus_reason_code` of each review
  item, never either individual rater's code.
- Agreement statistics (section 13); `gt_concern` and
  `recognized_from_prior_documents` counts.

### S2: exact-match failure reclassification (descriptive)

**Part A.** For the 19 frozen 7B exact-match C->W events (7B rows of
`one_step_opportunities.csv` with `target_next_stage_failure` true), the semantic
status of the destination condition:

- semantic INCORRECT (the event is also a semantic C->W);
- semantic CORRECT, reported as an **"exact-match-only failure under the
  semantic sensitivity definition"**;
- semantic AMBIGUOUS.

Reported in total, by family, by failure stage, and by whether the destination
response has 5+ non-special tokens (`is_5plus_tokens`, already in the frozen
trajectory table). The FROM stage of every exact-match C->W is exact-match
correct and therefore semantic CORRECT (section 6).

These events are never called "false failures": exact match remains a legitimate
primary target.

**Part B.** Semantic C->W transitions that are not exact-match C->W transitions
(their FROM stage is exact-match incorrect but semantic CORRECT), with the same
breakdowns. This keeps the reclassification symmetric.

### S3: semantic trajectory structure (descriptive)

For 7B, by family and in total:

- semantic CORRECT / INCORRECT / AMBIGUOUS counts by stage (clean, mild, medium,
  severe);
- semantic transition counts C->C, C->W, W->W, W->C over the 240 adjacent
  transitions (80 trajectories x 3), and transitions excluded because one end is
  AMBIGUOUS;
- trajectories with at least one semantic failure (C->W) and with at least one
  semantic recovery (W->C).

The frozen exact-match counts for the same cells are shown beside them for
context. No difference is computed.

### S4: semantic one-step warning discrimination

- Population: the semantic one-step population of section 15, FROM stages clean,
  mild and medium pooled across the four families: the semantic analogue of
  Phase-2D P1 (7B). Clean rows repeat across the four family trajectories exactly
  as in Phase 2D.
- Predictors: only the five frozen raw current-stage metrics, in the fixed order
  `mean_generated_token_probability`, `min_generated_token_probability`,
  `mean_predictive_entropy`, `max_predictive_entropy`, `mean_token_nll`, read
  from the FROM-stage row of `trajectory_long.csv` (7B).
- Orientation (frozen Phase 2D, section 5): probabilities negated; entropies and
  NLL as stored. No orientation is chosen from results, and an AUROC below 0.5 is
  reported as observed.
- No delta-from-clean, delta-from-previous, token-diagnostic, answer-length or
  stage predictor is part of S4.
- Statistics: AUROC (primary) and AUPRC / average precision (secondary
  descriptive, always with prevalence), computed by the reused Phase-2D functions.
- Support, bootstrap and validity: section 17.
- Descriptive context: the number and share of S4 positives whose destination
  response has 5+ non-special tokens.
- If the support rule is not met: report support only; no AUROC, AUPRC or
  interval is computed.

### S5: exact-match versus semantic context

A side-by-side table of the frozen Phase-2D P1 (7B) values (AUROC, interval,
AUPRC, interval, prevalence, n / positive / negative / clusters, copied from the
pinned Phase-2D files) and the S4 values, metric by metric. Plus a descriptive
population-overlap table: rows in both populations, rows only in the
exact-match population, rows only in the semantic population, and, on the common
rows, the 2 x 2 counts of exact-match target versus semantic target.

Row identity for the overlap table:

- An exact-match one-step opportunity and a semantic one-step opportunity are
  the same transition if and only if they have the same canonical opportunity
  key, which reuses the frozen one-step convention exactly:
  `opportunity_key = trajectory_key + "/" + current_stage + "->" + next_stage`,
  with `trajectory_key = model/family/image_id/question_id`
  (for example `7b/blur/<image_id>/<question_id>/clean->mild`). This is the
  `opportunity_key` column of `one_step_opportunities.csv` and equals the
  `transition_key` of the frozen trajectory layer
  (`TRAJECTORY_VALIDATION.md`, "Structure and cardinality").
- The exact-match key set is the `opportunity_key` values of the 7B rows of the
  pinned `one_step_opportunities.csv`. The semantic evaluator constructs the
  semantic opportunity keys independently, from `trajectory_long.csv` and the
  condition-level semantic labels, with the same formula, and requires every key
  to be unique.
- Matching is never by CSV row number or row order.
- "Common", "exact-match only" and "semantic only" are the set intersection and
  the two set differences of those key sets.

- No exact-minus-semantic difference is computed, and no paired comparison or
  difference interval is produced in v1.
- No improvement or degradation is claimed from the side-by-side values. The two
  populations differ, so the values are context, not a comparison.

## 17. Bootstrap and support (reused, not re-chosen)

- Cluster universe: the frozen 20 `sample_group_key` values in their frozen
  lexicographic order (`PHASE2D_METHODS.md` section 2).
- Draw matrix: `numpy.random.Generator(numpy.random.PCG64(20260929)).integers(0, 20, size=(10000, 20))`,
  SHA-256 `df1ef55900d80f4f011dfbb2c499e2ce67b1173f5a9a17364f468de0dd717754`;
  B = 10000; a cluster drawn k times contributes its eligible rows k times.
- A replicate is invalid if either class is absent; 95% percentile intervals
  (`numpy.percentile`, `method='linear'`) over valid replicates; reported as not
  estimable if valid replicates / 10000 < 0.95.
- Support rule (`PHASE2D_METHODS.md` section 10), applied to the S4 population
  after ambiguity exclusion: an estimate is produced only if positive rows >= 5,
  negative rows >= 5 and positive sample clusters >= 4. Otherwise S4 reports
  support only.
- The AUROC, AUPRC, interval and Mann-Whitney functions of
  `scripts/evaluate_3b_7b_early_warning.py` (SHA-256 pinned in section 4) are
  reused, not reimplemented. Before computing S4 the evaluator must reproduce the
  frozen Phase-2D P1 (7B) point estimates and intervals exactly for all five
  metrics, and stop otherwise.
- With 20 clusters the intervals may under-cover and are descriptive. No p-value
  is computed.
- The same seed, draw matrix and validity rule apply even if they turn out to be
  unfavourable; no alternative resampling scheme is introduced.

## 18. Interpretation archetypes

The archetypes are qualitative and are defined by this protocol, before any
label exists.
**No numerical percentage threshold is frozen for "large share", "some" or
"most", and none may be introduced after results are seen.** Assigning an
archetype requires a separately reviewed, post-result interpretation across the
full evidence (S1-S5). The evaluator does not assign an archetype.

Deciding evidence: S2 Part A (destination composition of the 19 exact-match C->W
events), S2 Part B and S3 (the semantic failure population), and S4 support and
values shown beside Phase-2D P1 (7B) (S5).

- **SEM-A: format confound dominant.** A large share of exact-match C->W
  destination states are semantic CORRECT, and the semantic warning support or
  performance materially changes relative to the side-by-side exact-match
  context. Permitted wording: "Exact-match failure structure in this pilot is
  substantially influenced by response-format / semantic-equivalence effects."
- **SEM-B: partial format confound.** Some exact-match failures are semantic
  CORRECT, but a meaningful semantic failure population remains. Permitted
  wording: "Response format contributes to the 7B exact-match failure structure,
  but does not account for all failures."
- **SEM-C: limited format confound.** Most exact-match failures remain semantic
  INCORRECT. Permitted wording: "The semantic sensitivity changes relatively few
  exact-match failures in this pilot."
- **SEM-D: inconclusive.** Too many AMBIGUOUS labels, or too little semantic
  failure support, to interpret the deciding evidence.

Fixed rules:

- "Materially changes" is a reviewed qualitative judgement from the side-by-side
  table. It is not a computed difference and not a test.
- If S2 and S3 are interpretable but S4 does not meet the support rule, an
  archetype from SEM-A to SEM-C may describe the failure structure only, and the
  report must state that the semantic warning component is not estimable.
- If S4 is estimated but a valid fraction is below 0.95, that interval is not
  estimable and cannot support any archetype.
- When S4 is estimated, its wording is limited to: "within this frozen 20-sample
  pilot, under the pre-defined semantic sensitivity definition, current-stage
  token-level uncertainty [discriminates / does not clearly discriminate]
  next-stage semantic failures", with the interval location stated.
- Agreement between the redundant metric pairs (mean / min probability; mean /
  max entropy) is not independent confirmation (`PHASE2D_METHODS.md` section 16).

## 19. Claim boundaries

This sensitivity analysis **can** evaluate whether the 7B exact-match failure
structure and one-step discrimination are sensitive to a pre-defined semantic
correctness criterion within this frozen 20-sample pilot.

It **cannot** establish:

- a universally correct semantic scoring standard;
- general VLM reliability;
- deployment performance or an operational warning rule;
- causal corruption effects;
- that exact match was "wrong";
- that 7B is superior or inferior to 3B;
- that sentence-style responses are always correct;
- that ground-truth concept occurrence implies correctness.

No "corrected accuracy" is reported (`INTERPRETATION_BOUNDARIES.md` section 2).
The semantic labels are the judgement of two raters under this rubric; they are
not ground truth.

### No model-size comparison

This analysis is 7B only. Semantic 7B results are not compared with 3B results,
and no statement is made that 7B is better or worse, that larger models are more
or less reliable, or that uncertainty works better or worse at 7B. 3B appears only
as background explaining why the sensitivity is needed for 7B (0 of 17 3B C->W
events end in a 5+ token response).

## 20. Deferred: repetition penalty and EOS

Explicitly out of scope and not combined with semantic relabelling:

- the inherited `repetition_penalty = 1.05`;
- EOS suppression through the penalty set;
- raw-top-1 EOS versus processed decoding continuation;
- any `repetition_penalty = 1.0` inference sensitivity.

These form a separate mechanism-level analysis under its own protocol
(`INTERPRETATION_BOUNDARIES.md` section 3). The semantic sensitivity requires no
new inference because all model responses are already stored.

## 21. Integrity gates for future code

Future scripts must pin and verify, and stop on any difference:

- this protocol's commit and the SHA-256 of its LF bytes;
- every input in section 4;
- model = 7B (`model_7b_id`, `model_7b_revision` as in section 3) and the 260
  condition keys;
- the exact set of generated answers used for review (SHA-256 of the canonical
  review-item table) and the review-item mapping file;
- the randomization seed 20261004 and the SHA-256 of the permutation;
- the clean-image resolution and hashes against `jpeg_manifest.csv`
  (section 10.3);
- valid reason codes: individual rater codes from the label's group and never
  `UNRESOLVED_RATER_DISAGREEMENT`; exactly one `consensus_reason_code` per
  human-reviewed item, consistent with its final label;
- unique canonical opportunity keys for the semantic one-step population
  (section 16, S5);
- Rater A and Rater B files, locked and committed before consensus;
- the consensus file and condition-level label table, committed before the
  semantic-warning evaluator is implemented;
- the original exact-match labels unchanged (`model_7b_is_correct` and every
  frozen derived table byte-identical);
- the Phase-2D draw-matrix hash and the exact reproduction of Phase-2D P1 (7B).

The semantic-warning evaluator reads no token-diagnostic file, imports no model
code, fits no model, and provides `--validate-only` (no S2-S5 quantity computed),
`--run` and `--check` (byte-identical regeneration) modes. Between consensus and
the official run, S2-S5 are not tabulated by hand or by any other script.

## 22. Future checkpoints (outline only; none performed here)

| checkpoint | content |
|---|---|
| 18B | implement the deterministic blinded review-packet generator and mapping (section 12); commit the generator, the text packet, image hashes and the hash of the mapping |
| 18C | independent human semantic review by Rater A and Rater B; lock and commit both rater files |
| 18D | consensus adjudication; commit consensus file, condition-level label table (section 14), mapping file and the agreement report (section 13) |
| 18E | implement the semantic-sensitivity evaluator (S1-S5) |
| 18F | freeze the evaluator before any warning result is seen (`--validate-only` only) |
| 18G | run the frozen evaluator exactly once; verify with `--check` |
| 18H | review and freeze the post-result interpretation |

## 23. Not done when this protocol was drafted

None of the following existed when this document was drafted, and none may be
created before the protocol-only freeze commit:

- No review packet was generated and no review item was constructed.
- No 7B answer was reviewed or labelled for this protocol; the schema checks in
  section 5.2 read no answer text.
- No semantic label, agreement statistic, semantic transition, support count or
  warning statistic exists.
- No inference was run, and no existing result file was modified.

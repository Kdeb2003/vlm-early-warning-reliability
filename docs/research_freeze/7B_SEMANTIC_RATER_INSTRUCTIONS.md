# 7B semantic review: instructions for the independent raters

**Status: operational restatement of the frozen protocol. This document introduces no new semantic
rule.** The only source of scientific rules is
`docs/research_freeze/7B_SEMANTIC_CORRECTNESS_SENSITIVITY_PROTOCOL.md`. The label definitions,
rubric rules A-M and reason codes below are copied from protocol sections 7, 8, 9 and 11. If this
document and the protocol ever differ, the protocol is correct.

| item | value |
|---|---|
| Protocol | commit `332e69cf790c3dd918831787df3eed483c73dad5`, SHA-256 (LF bytes) `cf39d141df0e777d09003b7530ad11fd873644a6c544582b92e241dab35a917f` |
| Review packet | `results/7b_semantic_sensitivity/review_packet/review_packet.csv`, commit `3fe93a7575ca70088ebeb40c0aa9c6cb836c9500`, SHA-256 `e2c47b51cc14dd7f369dea74efd38b29ab773f75e3d2593498cfade12dffd5f3` |
| Review items | 33, `SR001` to `SR033` |
| Blank response template | `results/7b_semantic_sensitivity/rater_setup/rater_response_template.csv` |
| Validator | `scripts/validate_7b_semantic_rater_file.py` |

## 1. Who rates, and independence

- There are two independent human raters, **Rater A** and **Rater B**.
- No LLM, automated judge or pre-filled suggestion may be used for any semantic judgement, at any
  stage.
- Each rater works alone, on their own copy of the blank template.

During the independent pass a rater must **not**:

- see the other rater's response file, or any part of it;
- discuss individual review items with anyone;
- discuss semantic labels or reason codes with anyone;
- open the private mapping file or any other private packet file except the images;
- look up the corruption family or severity of any item;
- look up failure or transition status of any item;
- look at uncertainty metrics;
- look at token diagnostics;
- look at Phase-2C or Phase-2D performance information for any item;
- open repository result files or trajectory tables (protocol section 10.4: blinding is procedural,
  because the committed tables contain the answers and their conditions).

## 2. Materials each rater receives

Only the frozen blinded materials (protocol section 10.1):

- `review_packet.csv`, which shows for each item only:
  - `review_item_id` (for example `SR001`);
  - `image_file` (the item's image, `SR001.jpg`);
  - `question`;
  - `ground_truth` (the frozen ground-truth answer);
  - `generated_answer` (the raw stored 7B answer);
- the folder of clean images `SR001.jpg` ... `SR033.jpg`.

The image is always the **clean** image of the scene. Several items can show the same image. Each
item is judged on its own.

Raters do not receive the private mapping file, the private image manifest, or any other file.

## 3. The three labels (protocol section 7)

Each review item receives exactly one of three labels.

**CORRECT.** The response answers the question with the same meaning as the frozen ground-truth
answer in ordinary language. Wording or response-format variation that does not alter the answer is
allowed.

**INCORRECT.** The response contradicts the ground truth; gives a different requested entity,
attribute, relation, count or polarity; contains the ground-truth word but uses it in a proposition
that does not answer the question correctly; or does not commit to an answer.

**AMBIGUOUS.** The response cannot be judged confidently from the question, clean image, ground truth
and response because of genuine semantic, annotation or granularity ambiguity.

AMBIGUOUS must **not** be used merely because a response is verbose, a full sentence, grammatical,
sentence-style, or contains extra harmless wording.

The reference for correctness is always the frozen ground truth. The clean image is shown only to
help interpret references and granularity (for example, what "it" refers to, or whether a word names
the same object as the ground truth). A rater's belief that the ground truth itself is wrong does not
make a different answer CORRECT. Such a belief is recorded with the `gt_concern` flag, not by
changing the label.

## 4. Rubric rules A-M (protocol section 8)

These rules are domain-general and were written before any review item existed. All examples are
synthetic; none is a pilot response.

**A. Sentence expansion.** A full sentence that asserts the ground-truth answer for the requested
property is CORRECT if the added proposition does not introduce a contradiction.
Example: Q "What color is the umbrella?", GT `red`, response "The umbrella is red." -> CORRECT
(`FORMAT_EXPANSION`).

**B. Synonyms.** Accept a genuine synonym that names the same concept in the context of the question.
Example: GT `sofa`, response "couch" -> CORRECT (`SYNONYM`).

**C. Morphology.** Singular/plural, articles, possessives, tense and other harmless grammatical
variation are accepted when the meaning is preserved.
Example: GT `bicycle`, response "bicycles" for "What vehicle is parked here?" -> CORRECT
(`GRAMMATICAL_VARIANT`), unless the question asks about number.

**D. Yes/no.** The response must preserve the requested polarity, and the proposition it states must
answer the question consistently.
Examples: Q "Are there any cups?", GT `yes`, response "Yes, there are cups on the table." ->
CORRECT. GT `no`, response "There are no cups." -> CORRECT. GT `yes`, response "No, there are
plates." -> INCORRECT (`WRONG_POLARITY`). GT `yes`, response "Yes, but there are no cups." ->
INCORRECT (`CONTRADICTORY_EXTRA_CONTENT`).

**E. Counts.** The numerical answer must be preserved. Numerals and number words are equivalent ("2"
and "two"). A different count is INCORRECT even if all other words match.
Example: GT `3`, response "There are two dogs." -> INCORRECT (`WRONG_COUNT`).

**F. Colours and attributes.** The requested attribute must agree semantically with the ground truth.
A different attribute value is INCORRECT. A near-equivalent colour or attribute term is CORRECT only
when, in ordinary use, it names the same value; when that is genuinely unclear, use AMBIGUOUS
(`AMBIGUOUS_GRANULARITY`).

**G. Relations and spatial answers.** The requested relation must be equivalent, not merely related.
"left" versus "right", "on" versus "under", or "in front of" versus "behind" are different answers.
Example: GT `left`, response "It is on the left side." -> CORRECT. GT `left`, response "It is next to
the plate." -> INCORRECT (`WRONG_RELATION`).

**H. Object and entity classes; granularity.** A synonym may be accepted (rule B). Hypernym or
hyponym substitutions are treated conservatively:

> Accept a granularity change only when, in context, it is an ordinary equivalent answer to the
> question and does not lose a distinction that the question explicitly asks for.

If the distinction is genuinely uncertain, use AMBIGUOUS (`AMBIGUOUS_GRANULARITY`) rather than
forcing CORRECT or INCORRECT.
Examples: Q "What animal is this?", GT `dog`, response "a puppy" -> CORRECT
(`ACCEPTABLE_GRANULARITY`) if nothing in the question distinguishes age; Q "Which kind of fruit is on
the plate?", GT `apple`, response "fruit" -> INCORRECT (`UNACCEPTABLE_GRANULARITY`), because the
question asks for the kind.

**I. Extra information.** Additional wording is allowed only when it does not contradict or
materially change the requested answer. Extra content that does not bear on the requested answer is
disregarded and is not fact-checked against the image. Extra content that bears on the requested
answer and contradicts or changes it makes the response INCORRECT (`CONTRADICTORY_EXTRA_CONTENT`).

**J. Ground-truth string occurrence.** **The mere presence of the ground-truth token or concept
inside a response is never by itself sufficient for CORRECT.** The response must assert the
ground-truth answer as the answer to the question that was asked.
Examples: Q "What is the man holding?", GT `umbrella`, response "The man is standing next to an
umbrella." -> INCORRECT (`WRONG_RELATION`). Q "What color is the car?", GT `white`, response "The car
is not white." -> INCORRECT (`WRONG_ENTITY_OR_ATTRIBUTE`). Q "What color is the cup?", GT `white`,
response "The white plate holds a blue cup." -> INCORRECT.

**K. No committed answer.** A response that offers several alternative answers ("red or blue"),
hedges without committing, refuses, describes something else, or is an incomplete sentence that stops
before stating the requested answer, is INCORRECT (`NO_COMMITTED_ANSWER`). An incomplete sentence
that has already fully asserted the requested answer before it stops is judged on what it asserts.

**L. Case, punctuation and spacing.** These never change the label.

**M. Consistency.** A rater applies these rules identically to every item and does not use the label
distribution, item order or any other item to decide an item. The rubric must not be changed after
any independent label or any disagreement has been seen.

## 5. Reason codes for an independent rater (protocol section 9)

Each label is accompanied by exactly one reason code from the group belonging to that label. Reason
codes are descriptive; they record why a rater chose a label and never determine correctness
mechanically. A reason code from another label's group is a validation error.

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

These 16 codes are the only codes an independent rater may use. The protocol also defines a
consensus-only code for the later consensus file; it is never valid in an independent rater file,
and the validator rejects it.

## 6. What to record for each item (protocol section 11)

Each rater fills one row per review item, with exactly these six fields:

| field | content |
|---|---|
| `review_item_id` | the frozen ID (`SR001` ... `SR033`), already filled in; never edited |
| `semantic_label` | `CORRECT`, `INCORRECT` or `AMBIGUOUS` |
| `reason_code` | one code from section 5 matching the chosen label |
| `gt_concern` | `True` if the rater thinks the ground truth may be wrong, otherwise `False` (descriptive only; never changes the label) |
| `recognized_from_prior_documents` | `True` if the rater recognizes the response from a project document, otherwise `False` |
| `note` | free text |

Note rules:

- A note is **required** for `OTHER_INCORRECT` and for `GENUINELY_AMBIGUOUS`.
- For every other reason code the note may be blank or contain a short clarification.
- A note must not contain a line break.

## 7. The recognition flag

Set `recognized_from_prior_documents = True` if you recognize that specific response from a project
document (protocol section 11; some 7B responses are quoted in committed documents, protocol
section 10.4). Recognition does not change the label mechanically. It is descriptive provenance only.

## 8. File format

- Copy the blank template to a new file of your own and fill it in. Never edit the template itself.
- Keep exactly the six columns, in the given order, and the 33 rows in the given order
  (`SR001` ... `SR033`). Do not add, remove or reorder rows or columns.
- Every field except `note` must be filled in every row.
- Values are case-sensitive and must be written exactly as shown: `CORRECT`, `INCORRECT`,
  `AMBIGUOUS`, the reason codes as listed, and `True` / `False`. No extra spaces.
- Save as UTF-8 without a byte-order mark, with LF line endings. (Some spreadsheet programs add a
  byte-order mark or CRLF line endings; the validator rejects such files with a clear message.)
- Check the finished file with:

      python scripts/validate_7b_semantic_rater_file.py --rater-file <path to your file>

  On success it prints only `VALID RATER FILE`, the row count and the file's SHA-256. It never prints
  or counts labels.

## 9. Revising your own entries before your lock

A rater may revise their own earlier entries while their independent review is still in progress,
before their local lock commit (section 11). Any revision:

- uses only that item's permitted blinded materials (section 2) and the frozen rubric;
- does not use the other rater in any way;
- does not use label frequencies or label distributions;
- does not use another review item's label as evidence for the current item.

Once the local lock commit exists, no revision of any kind is allowed. This is a workflow rule only;
it does not change any semantic definition.

## 10. Unreadable or corrupted material

If any required material for an item cannot be viewed or read, is missing, or appears technically
corrupted (for example an `SRxxx.jpg` image will not open), the rater must **not** guess and must
**not** assign a label merely to complete the file. Instead the rater:

- stops the review;
- reports the affected `review_item_id` and the technical problem to the coordinator;
- does not open the private mapping or any repository result to repair the problem;
- waits for integrity verification before continuing.

A technical failure is not a semantic category. AMBIGUOUS must not be used merely because material
is technically unavailable.

## 11. Independent lock points (performed later, not now)

A rater file is **not** considered locked merely because it passes validation. Each rater works on
their **own local rater branch**. Both branches start from the same frozen setup commit of this
checkpoint; the branch names are assigned separately later.

When a rater finishes:

1. validate the completed rater CSV with the frozen validator
   (`scripts/validate_7b_semantic_rater_file.py`);
2. record and freeze the completed file's SHA-256;
3. stage **only** their own completed rater file;
4. create a **local** commit containing only that completed rater file;
5. record the local commit SHA;
6. **do not push** that branch yet;
7. report only completion status, the file SHA-256 and the local commit SHA to the coordinator.
   Label contents are never sent to the other rater.

That local commit is the rater's **independent lock point**. After it exists:

- the completed rater file is never edited or amended;
- no second, "corrected" independent file may replace it;
- the rater does not inspect the other rater's labels.

A Git commit is not permission to look at the other rater's work. Both raters must independently
reach their own local lock commits **before either rater branch is pushed**.

Only after **both** raters have confirmed to the coordinator that their independent local lock commit
exists:

- Rater A pushes their locked branch;
- Rater B pushes their locked branch.

When both locked rater branches are pushed and their commit SHAs and file SHA-256 values are
verified, the independent-review phase is complete. Only then may later work:

- bring both locked rater files together;
- calculate inter-rater agreement (protocol section 13);
- reveal either rater's labels to the other rater;
- begin consensus adjudication (protocol section 11).

No agreement calculation or consensus discussion may begin merely because one rater finished first.

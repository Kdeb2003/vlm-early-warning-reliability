# GQA Pilot Specification

## 1. Dataset Source

- Dataset: GQA
- Hugging Face repository: `lmms-lab-encoder/GQA`
- Instruction configuration: `val_balanced_instructions`
- Image configuration: `val_balanced_images`
- Split: `val`
- Revision: `a6e72d6`

## 2. Pilot Size

- Final pilot size: 20 samples
- Sampling unit: `image_id`
- All 20 final samples have unique image IDs.
- Each sample consists of one image, one question, and one ground-truth answer.

## 3. Candidate Sampling

Candidate samples were selected reproducibly from the GQA validation-balanced instructions.

- Batch 1 used random seed `42`.
- Batch 2 used random seed `123`.
- Streaming access was used instead of downloading the complete GQA dataset.
- Duplicate image IDs were excluded.
- Batch 2 explicitly excluded all image IDs already sampled in Batch 1.
- 40 candidates were generated in each batch.
- Total candidates manually reviewed: 80.

## 4. Manual Screening

Each candidate was manually checked using the clean image, question, and ground-truth answer.

A candidate was considered suitable when:

1. The question had a clear and objective interpretation.
2. The provided ground-truth answer could be reasonably verified from the clean image.
3. The image-question-answer combination was suitable for the planned pilot corruptions.
4. The question did not depend on an unclear or ambiguous object/reference.
5. The sample did not require subjective judgement.

Candidates were rejected when the question or ground truth was ambiguous, the referenced object was unclear, the wording was unreliable, or the answer could not be confidently verified from the clean image.

## 5. Corruption Protocol

The first controlled image-quality corruptions used in the pilot are:

- Dark / under-exposure
- Gaussian blur
- Gaussian noise
- JPEG compression

Each corruption is applied independently to the original clean image.
Corruptions are not applied sequentially to one another.

For example, the blurred image is generated directly from the clean
image rather than from an already-darkened image.

This allows the effect of each corruption type to be studied separately.

Three severity levels are used for each corruption:

| Corruption | Mild | Medium | Severe |
|---|---:|---:|---:|
| Dark / under-exposure | brightness × 0.75 | brightness × 0.50 | brightness × 0.25 |
| Gaussian blur | radius 1 | radius 3 | radius 5 |
| Gaussian noise | σ = 10 | σ = 25 | σ = 50 |
| JPEG compression | quality 70 | quality 40 | quality 15 |

The severity values were selected as pilot settings after visual
inspection to provide a clear mild → medium → severe degradation
progression while keeping the image content broadly recognizable.

These values are pilot parameters and are not treated as universal
corruption thresholds.

The underlying question and ground-truth answer remain unchanged across
all corruption conditions.

No geometric transformations are included in the current pilot because
they could change the semantic meaning of spatial or relational questions.

## 6. Final Pilot

After manual screening of 80 candidates, 20 samples were selected for the final pilot.

The final pilot contains:

- 20 samples
- 20 unique image IDs
- 20 samples marked `pilot_safe = yes`

Question-type distribution:

- `obj`: 2
- `rel`: 7
- `attr`: 6
- `global`: 2
- `cat`: 3

The final manifest is stored at:

`data/pilot/gqa_pilot_manifest.csv`

## 7. Scoring Rule

The VLM is prompted to provide a short answer.

Before comparison, both the model prediction and the GQA ground-truth
answer are normalized for:

- Case
- Leading/trailing whitespace
- Punctuation

The normalized prediction is first compared with the normalized
ground-truth answer using exact comparison.

This produces the primary pilot correctness label.

However, exact mismatch may occasionally occur when the model produces
a semantically reasonable alternative to the dataset answer.

Examples may include distinctions such as:

- path vs sidewalk
- vase vs plant

Therefore, mismatched cases may additionally receive a manual diagnostic
review and be marked as potentially ambiguous or reasonable alternatives.

This manual review is used to understand individual failure cases and
does not silently replace the predefined automatic scoring rule.

## 8. Important Experimental Rule

The final 20 samples were selected based only on dataset quality and pilot suitability.

They were **not** selected based on whether the development VLM answers them correctly.

Clean-correct filtering, if required by the later experimental protocol, will only be performed after the selected VLM has been run on the clean pilot samples.


## 9. Clean Baseline and Uncertainty Signals

Before applying image corruptions, the selected VLM was evaluated on the
20 clean pilot samples.

For every sample, the following outputs were recorded:

- Generated answer
- Mean generated-token probability
- Minimum generated-token probability
- Mean predictive entropy
- Answer correctness

The clean evaluation provides the reference condition against which
all corrupted-image results will be compared.

The uncertainty measurements are interpreted as follows:

- Mean generated-token probability:
  average probability assigned to the tokens actually generated by the model.

- Minimum generated-token probability:
  the lowest probability encountered among the generated answer tokens.

- Predictive entropy:
  a measure of how spread out the model's possible next-token probability
  distribution is. Higher entropy generally indicates greater uncertainty.

The purpose of the later degradation experiments is to determine whether
these uncertainty signals change systematically as image quality
deteriorates, particularly before the model begins producing incorrect
answers.
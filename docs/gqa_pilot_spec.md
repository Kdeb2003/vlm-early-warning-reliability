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

## 5. Corruption Compatibility

The first planned image-quality corruptions are:

- Blur
- Noise
- JPEG compression
- Downsampling

For the final pilot, the underlying ground-truth answer should remain conceptually unchanged when these image-quality degradations are applied.

No corruptions were applied during dataset selection.

Geometric and color transformations are not part of this initial pilot screening and require separate consideration because they may change the semantic meaning of some questions.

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

The VLM will be prompted to provide a short answer.

Before exact comparison, both the model prediction and the GQA ground-truth answer will be normalized for:

- Case
- Leading/trailing whitespace
- Punctuation

The normalized model prediction will then be compared with the normalized ground-truth answer using exact comparison.

No LLM judge will be used for the pilot.

## 8. Important Experimental Rule

The final 20 samples were selected based only on dataset quality and pilot suitability.

They were **not** selected based on whether the development VLM answers them correctly.

Clean-correct filtering, if required by the later experimental protocol, will only be performed after the selected VLM has been run on the clean pilot samples.
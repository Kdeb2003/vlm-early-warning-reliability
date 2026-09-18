# Development VLM Selection

## Selected Model

- Model ID: `Qwen/Qwen2.5-VL-3B-Instruct`
- Task: image + text -> short text answer
- Intended use: development model for the initial VLM Early-Warning Reliability pipeline
- Final three-model comparison: not fixed yet

## Why this model was selected

Qwen2.5-VL-3B-Instruct was selected as the initial development VLM because it:

1. supports multimodal image + text input;
2. performs autoregressive text generation;
3. uses the Hugging Face Transformers generation interface, which can later expose generated token IDs, scores, and logits;
4. is available as a public and reproducible checkpoint;
5. is small enough to run comfortably on the FAU Alex A40 GPU;
6. has strong visual-question-answering capability for a compact model;
7. is suitable for deterministic short-answer generation required by the GQA pilot;
8. allows the later reliability pipeline to study token probabilities and entropy without changing the core model architecture.

## Frozen Generation Configuration

- Model dtype: `torch.bfloat16`
- `do_sample = False`
- `num_beams = 1`
- `max_new_tokens = 16`
- Training/fine-tuning: none
- Quantization for FAU reference run: none
- Exact model revision: `c747f21f03e7d0792c30766310bd7d8de17eeeb3`

## Fixed Prompt Template

```text
Answer the following question with only a short answer.
Do not provide an explanation.

Question: {question}
```

## Initial Smoke-Test Sample

- Image ID: `2353402`
- Question ID: `0121906`
- Question: `Which kind of vehicle is it?`
- GQA ground truth: `train`

The first objective is only to confirm that one clean GQA image and question can be processed successfully by the frozen development model on FAU.

Logits, token probabilities, entropy, corruptions, EWMA, and CUSUM are intentionally outside this smoke-test step.

"""Clean token-level uncertainty extraction for a single GQA sample.

Reuses the exact frozen model/config loading from run_clean_inference.py
(same model, revision, processor, image preprocessing, prompt, dtype, and
deterministic generation settings). Adds per-step raw-logit probability and
predictive entropy extraction on top of that proven generation path. No
training, no weight updates, no quantization.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, GenerationConfig, Qwen2_5_VLForConditionalGeneration

from run_clean_inference import DEFAULT_CONFIG_PATH, load_config, resolve_dtype


def check_output_logits_supported() -> None:
    if not hasattr(GenerationConfig(), "output_logits"):
        raise RuntimeError(
            "This Transformers installation's GenerationConfig has no "
            f"'output_logits' attribute (transformers=={transformers.__version__}). "
            "Per project policy this is a stop condition: raw per-step logits "
            "are required and must not be silently substituted with scores or "
            "another quantity."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-path", required=True, help="Path to the input image.")
    parser.add_argument("--question", required=True, help="Question text.")
    parser.add_argument("--image-id", required=True, help="Dataset image_id.")
    parser.add_argument("--question-id", required=True, help="Dataset question_id.")
    parser.add_argument("--ground-truth", default=None, help="Optional ground-truth answer.")
    parser.add_argument("--output-json", default=None, help="Optional path to save the result JSON.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the YAML inference config (default: configs/qwen2_5_vl_3b.yaml in the repo).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    model_id = config["model_id"]
    revision = config["revision"]
    dtype = resolve_dtype(config["dtype"])
    do_sample = config["do_sample"]
    num_beams = config["num_beams"]
    max_new_tokens = config["max_new_tokens"]
    prompt_template = config["prompt_template"]

    check_output_logits_supported()

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        revision=revision,
        dtype=dtype,
        device_map="auto",
    )
    model.eval()

    image = Image.open(args.image_path).convert("RGB")
    prompt = prompt_template.format(question=args.question)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[chat_text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    try:
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                do_sample=do_sample,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
                return_dict_in_generate=True,
                output_scores=True,
                output_logits=True,
            )
    except TypeError as exc:
        raise RuntimeError(
            "model.generate() rejected output_logits=True "
            f"(transformers=={transformers.__version__}): {exc}. Per project "
            "policy, stopping rather than substituting output_scores or "
            "top-k logits."
        ) from exc

    if outputs.logits is None:
        raise RuntimeError(
            "model.generate() returned output_logits=None despite "
            "output_logits=True being requested. Per project policy, "
            "stopping rather than substituting another quantity."
        )

    new_tokens_per_sample = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(inputs.input_ids, outputs.sequences)
    ]
    new_token_ids = new_tokens_per_sample[0]

    num_steps = len(new_token_ids)
    if len(outputs.logits) != num_steps:
        raise RuntimeError(
            "Token/logits alignment mismatch: "
            f"{num_steps} generated tokens vs {len(outputs.logits)} per-step "
            "logits entries. Stopping rather than guessing an alignment."
        )

    generated_answer = processor.batch_decode(
        new_tokens_per_sample, skip_special_tokens=True, clean_up_tokenization_spaces=True
    )[0].strip()

    special_ids = set(processor.tokenizer.all_special_ids)

    per_step = []
    excluded_special_token_steps = []
    for step_index in range(num_steps):
        token_id = int(new_token_ids[step_index].item())
        step_logits = outputs.logits[step_index][0].to(torch.float32)

        argmax_token_id = int(torch.argmax(step_logits).item())
        if argmax_token_id != token_id:
            raise RuntimeError(
                f"Step {step_index}: generated token id {token_id} does not "
                f"match argmax(raw_step_logits) = {argmax_token_id}. Under "
                "do_sample=False, num_beams=1 the generated token must equal "
                "the raw-logit argmax. Stopping because the raw-logit "
                "probability interpretation would need review."
            )

        log_probs = torch.log_softmax(step_logits, dim=-1)
        probs = torch.exp(log_probs)

        p_token = probs[token_id].item()
        if not (0.0 <= p_token <= 1.0 + 1e-5):
            raise RuntimeError(
                f"Step {step_index}: generated-token probability {p_token} is "
                "outside [0, 1]. Stopping rather than continuing with an "
                "invalid value."
            )

        entropy_t = -(probs * log_probs).sum().item()
        if not torch.isfinite(torch.tensor(entropy_t)) or entropy_t < -1e-6:
            raise RuntimeError(
                f"Step {step_index}: predictive entropy {entropy_t} is not a "
                "finite, non-negative value. Stopping rather than continuing "
                "with an invalid value."
            )

        token_string = processor.tokenizer.convert_ids_to_tokens([token_id])[0]
        is_special_token = token_id in special_ids
        if is_special_token:
            excluded_special_token_steps.append(step_index)

        per_step.append(
            {
                "step_index": step_index,
                "token_id": token_id,
                "token_string": token_string,
                "is_special_token": is_special_token,
                "generated_token_probability": p_token,
                "predictive_entropy": entropy_t,
            }
        )

    non_special_steps = [step for step in per_step if not step["is_special_token"]]
    if not non_special_steps:
        raise RuntimeError(
            "No non-special generated tokens were produced; cannot compute "
            "aggregate answer-confidence metrics. Stopping with a clear error "
            "rather than reporting metrics over zero tokens."
        )

    non_special_probs = [step["generated_token_probability"] for step in non_special_steps]
    non_special_entropies = [step["predictive_entropy"] for step in non_special_steps]

    mean_generated_token_probability = sum(non_special_probs) / len(non_special_probs)
    min_generated_token_probability = min(non_special_probs)
    mean_predictive_entropy = sum(non_special_entropies) / len(non_special_entropies)

    print(generated_answer)

    if args.output_json:
        result = {
            "image_id": args.image_id,
            "question_id": args.question_id,
            "question": args.question,
            "ground_truth": args.ground_truth,
            "generated_answer": generated_answer,
            "model_id": model_id,
            "model_revision": revision,
            "dtype": config["dtype"],
            "do_sample": do_sample,
            "num_beams": num_beams,
            "max_new_tokens": max_new_tokens,
            "entropy_log_base": "natural",
            "entropy_unit": "nats",
            "generated_token_ids": [int(t) for t in new_token_ids.tolist()],
            "per_step": per_step,
            "excluded_special_token_steps": excluded_special_token_steps,
            "mean_generated_token_probability": mean_generated_token_probability,
            "min_generated_token_probability": min_generated_token_probability,
            "mean_predictive_entropy": mean_predictive_entropy,
            "num_generated_steps": num_steps,
            "num_non_special_answer_tokens": len(non_special_steps),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()

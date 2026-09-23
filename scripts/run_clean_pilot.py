"""Clean token-level uncertainty extraction across the frozen 20-sample GQA pilot.

Reuses the exact frozen model/config loading from run_clean_inference.py and
the exact validated per-step logits/probability/entropy methodology from
run_clean_uncertainty.py (same model, revision, processor, image
preprocessing, prompt, dtype, deterministic generation settings, raw-logit
argmax check, and natural-log entropy formula). The model and processor are
loaded once and reused sequentially across all pilot samples. No training,
no weight updates, no quantization.
"""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from run_clean_inference import DEFAULT_CONFIG_PATH, load_config, resolve_dtype
from run_clean_uncertainty import check_output_logits_supported

REQUIRED_MANIFEST_COLUMNS = ["image_id", "question_id", "question", "ground_truth"]

SUMMARY_COLUMNS = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "generated_answer",
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "num_generated_steps",
    "num_non_special_answer_tokens",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="CSV with at least image_id, question_id, question, ground_truth columns.",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        required=True,
        help="Directory containing <image_id><image-ext> files.",
    )
    parser.add_argument("--image-ext", default=".jpg", help="Image file extension (default: .jpg).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write per-sample JSON results and summary.csv.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the YAML inference config (default: configs/qwen2_5_vl_3b.yaml in the repo).",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=20,
        help="Exact number of manifest rows required (default: 20, the frozen pilot size).",
    )
    return parser.parse_args()


def load_manifest(manifest_path: Path, expected_count: int) -> list:
    with open(manifest_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Manifest {manifest_path} is missing required columns: {missing}")
        rows = list(reader)

    if len(rows) != expected_count:
        raise ValueError(
            f"Manifest {manifest_path} has {len(rows)} rows; expected exactly "
            f"{expected_count}. Stopping rather than running a different sample set."
        )

    seen = set()
    for row in rows:
        key = (row["image_id"], row["question_id"])
        if key in seen:
            raise ValueError(
                f"Duplicate sample in manifest: image_id={row['image_id']} "
                f"question_id={row['question_id']}"
            )
        seen.add(key)

    return rows


def process_sample(
    processor,
    model,
    prompt_template: str,
    do_sample: bool,
    num_beams: int,
    max_new_tokens: int,
    image_path: Path,
    question: str,
) -> dict:
    image = Image.open(image_path).convert("RGB")
    prompt = prompt_template.format(question=question)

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
            f"model.generate() rejected output_logits=True: {exc}. Per project "
            "policy, stopping rather than substituting output_scores or "
            "top-k logits."
        ) from exc

    if outputs.logits is None:
        raise RuntimeError(
            "model.generate() returned output_logits=None despite "
            "output_logits=True being requested. Per project policy, "
            "stopping rather than substituting another quantity."
        )

    if outputs.scores is None:
        raise RuntimeError(
            "model.generate() returned output_scores=None despite "
            "output_scores=True being requested. Per project policy, "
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
    if len(outputs.scores) != num_steps:
        raise RuntimeError(
            "Token/scores alignment mismatch: "
            f"{num_steps} generated tokens vs {len(outputs.scores)} per-step "
            "scores entries. Stopping rather than guessing an alignment."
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
        step_scores = outputs.scores[step_index][0].to(torch.float32)

        processed_argmax_token_id = int(torch.argmax(step_scores).item())
        if processed_argmax_token_id != token_id:
            raise RuntimeError(
                f"Step {step_index}: generated token id {token_id} does not "
                f"match argmax(processed outputs.scores) = "
                f"{processed_argmax_token_id}. Under do_sample=False, "
                "num_beams=1 the generated token must equal the argmax of "
                "the post-logits-processor scores actually used for "
                "decoding (raw outputs.logits is used only for the "
                "uncertainty calculations below, and can legitimately "
                "differ from outputs.scores once logits processors such as "
                "repetition_penalty are active). Stopping because the "
                "decoding-consistency interpretation would need review."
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

    return {
        "generated_answer": generated_answer,
        "generated_token_ids": [int(t) for t in new_token_ids.tolist()],
        "per_step": per_step,
        "excluded_special_token_steps": excluded_special_token_steps,
        "mean_generated_token_probability": sum(non_special_probs) / len(non_special_probs),
        "min_generated_token_probability": min(non_special_probs),
        "mean_predictive_entropy": sum(non_special_entropies) / len(non_special_entropies),
        "num_generated_steps": num_steps,
        "num_non_special_answer_tokens": len(non_special_steps),
    }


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

    rows = load_manifest(args.manifest, args.expected_count)

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        revision=revision,
        dtype=dtype,
        device_map="auto",
    )
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    processed_ids = set()

    for row in rows:
        image_id = row["image_id"]
        question_id = row["question_id"]
        question = row["question"]
        ground_truth = row.get("ground_truth")

        image_path = args.image_dir / f"{image_id}{args.image_ext}"
        if not image_path.exists():
            raise FileNotFoundError(
                f"[image_id={image_id} question_id={question_id}] image not "
                f"found at {image_path}."
            )

        try:
            sample_result = process_sample(
                processor=processor,
                model=model,
                prompt_template=prompt_template,
                do_sample=do_sample,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
                image_path=image_path,
                question=question,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Validation failed for sample image_id={image_id} "
                f"question_id={question_id}: {exc}"
            ) from exc

        result = {
            "image_id": image_id,
            "question_id": question_id,
            "question": question,
            "ground_truth": ground_truth,
            "generated_answer": sample_result["generated_answer"],
            "model_id": model_id,
            "model_revision": revision,
            "dtype": config["dtype"],
            "do_sample": do_sample,
            "num_beams": num_beams,
            "max_new_tokens": max_new_tokens,
            "entropy_log_base": "natural",
            "entropy_unit": "nats",
            "generated_token_ids": sample_result["generated_token_ids"],
            "per_step": sample_result["per_step"],
            "excluded_special_token_steps": sample_result["excluded_special_token_steps"],
            "mean_generated_token_probability": sample_result["mean_generated_token_probability"],
            "min_generated_token_probability": sample_result["min_generated_token_probability"],
            "mean_predictive_entropy": sample_result["mean_predictive_entropy"],
            "num_generated_steps": sample_result["num_generated_steps"],
            "num_non_special_answer_tokens": sample_result["num_non_special_answer_tokens"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        output_path = args.output_dir / f"{image_id}_{question_id}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        summary_rows.append(
            {
                "image_id": image_id,
                "question_id": question_id,
                "question": question,
                "ground_truth": ground_truth,
                "generated_answer": result["generated_answer"],
                "mean_generated_token_probability": result["mean_generated_token_probability"],
                "min_generated_token_probability": result["min_generated_token_probability"],
                "mean_predictive_entropy": result["mean_predictive_entropy"],
                "num_generated_steps": result["num_generated_steps"],
                "num_non_special_answer_tokens": result["num_non_special_answer_tokens"],
            }
        )
        processed_ids.add((image_id, question_id))

        print(f"{image_id}\t{question_id}\t{result['generated_answer']}")

    if len(processed_ids) != args.expected_count:
        raise RuntimeError(
            f"Processed {len(processed_ids)} unique samples; expected exactly "
            f"{args.expected_count}."
        )

    summary_path = args.output_dir / "summary.csv"
    with open(summary_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)


if __name__ == "__main__":
    main()

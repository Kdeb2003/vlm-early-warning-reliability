"""Minimal, frozen-config VLM inference smoke test.

Loads Qwen2.5-VL-3B-Instruct per configs/qwen2_5_vl_3b.yaml and runs a
single image + question through generation. No training, no weight
updates, no quantization. Deterministic decoding only.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "qwen2_5_vl_3b.yaml"

REQUIRED_CONFIG_KEYS = [
    "model_id",
    "revision",
    "dtype",
    "do_sample",
    "num_beams",
    "max_new_tokens",
    "prompt_template",
]

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"Config {config_path} is missing required keys: {missing}")

    return config


def resolve_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name not in DTYPE_MAP:
        raise ValueError(
            f"Unsupported dtype '{dtype_name}' in config. "
            f"Supported values: {sorted(DTYPE_MAP)}"
        )
    return DTYPE_MAP[dtype_name]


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

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            do_sample=do_sample,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
        )

    new_tokens = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    generated_answer = processor.batch_decode(
        new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True
    )[0].strip()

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
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()

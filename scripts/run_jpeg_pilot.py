"""JPEG-recompression uncertainty extraction across the frozen JPEG manifest.

Reuses the exact frozen model/config loading from run_clean_inference.py,
the exact validated per-step logits/probability/entropy generation function
(process_sample) from run_clean_pilot.py, and the output-logits support
check from run_clean_uncertainty.py. Nothing about model loading, processor
loading, prompt formatting, generation, raw-logit extraction, probability
calculation, entropy calculation, or special-token handling is reimplemented
here — process_sample is called unmodified, so JPEG runs use identical
methodology to the clean pilot. Only two additional frozen aggregate
metrics (max_predictive_entropy, mean_token_nll) are derived here, from the
same per_step records process_sample already returns, using the same
formulas documented in docs/uncertainty_metrics.md and already validated in
scripts/derive_clean_uncertainty_metrics.py.

The corrupted input image is located exclusively via the manifest's
`output_image_path` column (a portable POSIX-style path). `source_image_path`
is provenance-only metadata recorded at generation time and is never
dereferenced here.

The model and processor are loaded once and reused sequentially across all
manifest conditions. No training, no weight updates, no quantization.
"""

import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from run_clean_inference import DEFAULT_CONFIG_PATH, load_config, resolve_dtype
from run_clean_pilot import process_sample
from run_clean_uncertainty import check_output_logits_supported

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data" / "pilot" / "jpeg_manifest.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "jpeg_pilot"

REQUIRED_MANIFEST_COLUMNS = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "severity",
    "jpeg_quality",
    "jpeg_subsampling",
    "jpeg_optimize",
    "jpeg_progressive",
    "output_image_path",
]

EXPECTED_QUALITIES = {"mild": 70, "medium": 40, "severe": 15}
EXPECTED_SUBSAMPLING = 2
EXPECTED_OPTIMIZE = False
EXPECTED_PROGRESSIVE = False
EXPECTED_PER_SEVERITY = 20
EXPECTED_TOTAL_ROWS = 60
JPEG_MAGIC_BYTES = b"\xff\xd8\xff"

SUMMARY_COLUMNS = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "corruption",
    "severity",
    "jpeg_quality",
    "jpeg_subsampling",
    "jpeg_optimize",
    "jpeg_progressive",
    "generated_answer",
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
    "num_generated_steps",
    "num_non_special_answer_tokens",
]


def parse_bool_str(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"Expected 'True' or 'False', got {value!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to the JPEG-recompression manifest CSV (default: data/pilot/jpeg_manifest.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write per-condition JSON results and summary.csv (default: results/jpeg_pilot).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the YAML inference config (default: configs/qwen2_5_vl_3b.yaml in the repo).",
    )
    parser.add_argument(
        "--image-id",
        default=None,
        help="Smoke-test mode: run only this image_id. Must be combined with --severity.",
    )
    parser.add_argument(
        "--severity",
        choices=sorted(EXPECTED_QUALITIES),
        default=None,
        help="Smoke-test mode: run only this severity. Must be combined with --image-id.",
    )
    return parser.parse_args()


def load_jpeg_manifest(manifest_path: Path) -> list:
    with open(manifest_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Manifest {manifest_path} is missing required columns: {missing}")
        rows = list(reader)

    if len(rows) != EXPECTED_TOTAL_ROWS:
        raise ValueError(
            f"Manifest {manifest_path} has {len(rows)} rows; expected exactly "
            f"{EXPECTED_TOTAL_ROWS}. Stopping rather than running a different "
            "condition set."
        )

    image_ids = {row["image_id"] for row in rows}
    if len(image_ids) != 20:
        raise ValueError(
            f"Manifest has {len(image_ids)} unique image IDs; expected exactly 20."
        )

    id_counts = Counter(row["image_id"] for row in rows)
    bad_id_counts = {k: v for k, v in id_counts.items() if v != 3}
    if bad_id_counts:
        raise ValueError(
            f"Every image_id must occur exactly 3 times; violations: {bad_id_counts}"
        )

    severity_counts = Counter(row["severity"] for row in rows)
    unexpected_severities = set(severity_counts) - set(EXPECTED_QUALITIES)
    if unexpected_severities:
        raise ValueError(f"Unexpected severity values in manifest: {unexpected_severities}")
    for severity in EXPECTED_QUALITIES:
        count = severity_counts.get(severity, 0)
        if count != EXPECTED_PER_SEVERITY:
            raise ValueError(
                f"Expected exactly {EXPECTED_PER_SEVERITY} '{severity}' rows, "
                f"found {count}."
            )

    for row in rows:
        expected_quality = EXPECTED_QUALITIES[row["severity"]]
        actual_quality = int(row["jpeg_quality"])
        if actual_quality != expected_quality:
            raise ValueError(
                f"image_id={row['image_id']} severity={row['severity']}: "
                f"jpeg_quality={actual_quality} does not match the frozen "
                f"quality {expected_quality}."
            )
        actual_subsampling = int(row["jpeg_subsampling"])
        if actual_subsampling != EXPECTED_SUBSAMPLING:
            raise ValueError(
                f"image_id={row['image_id']} severity={row['severity']}: "
                f"jpeg_subsampling={actual_subsampling} does not match the "
                f"frozen subsampling {EXPECTED_SUBSAMPLING}."
            )
        if parse_bool_str(row["jpeg_optimize"]) != EXPECTED_OPTIMIZE:
            raise ValueError(
                f"image_id={row['image_id']} severity={row['severity']}: "
                f"jpeg_optimize={row['jpeg_optimize']!r} does not match the "
                f"frozen setting {EXPECTED_OPTIMIZE}."
            )
        if parse_bool_str(row["jpeg_progressive"]) != EXPECTED_PROGRESSIVE:
            raise ValueError(
                f"image_id={row['image_id']} severity={row['severity']}: "
                f"jpeg_progressive={row['jpeg_progressive']!r} does not match "
                f"the frozen setting {EXPECTED_PROGRESSIVE}."
            )

    seen = set()
    for row in rows:
        key = (row["image_id"], row["question_id"], row["severity"])
        if key in seen:
            raise ValueError(f"Duplicate manifest row: {key}")
        seen.add(key)

    for row in rows:
        image_path = Path(row["output_image_path"])
        if not image_path.exists():
            raise FileNotFoundError(
                f"output_image_path does not exist: {image_path} "
                f"(image_id={row['image_id']} severity={row['severity']})"
            )
        if image_path.suffix.lower() != ".jpg":
            raise ValueError(f"output_image_path is not a .jpg file: {image_path}")
        with open(image_path, "rb") as img_f:
            header = img_f.read(len(JPEG_MAGIC_BYTES))
        if header != JPEG_MAGIC_BYTES:
            raise ValueError(
                f"File at {image_path} does not have JPEG magic bytes; refusing "
                "to treat a non-JPEG file as JPEG."
            )

    return rows


def select_rows(rows: list, image_id: str | None, severity: str | None) -> tuple:
    if bool(image_id) != bool(severity):
        raise ValueError(
            "--image-id and --severity must be provided together for a "
            "smoke test, or omitted together to run the full manifest."
        )

    if not image_id:
        return rows, False

    matching = [row for row in rows if row["image_id"] == image_id and row["severity"] == severity]
    if len(matching) != 1:
        raise ValueError(
            f"Expected exactly 1 manifest row for image_id={image_id} "
            f"severity={severity}, found {len(matching)}."
        )
    return matching, True


def derive_extra_metrics(per_step: list) -> dict:
    non_special_steps = [step for step in per_step if not step["is_special_token"]]
    probs = [step["generated_token_probability"] for step in non_special_steps]
    entropies = [step["predictive_entropy"] for step in non_special_steps]
    return {
        "max_predictive_entropy": max(entropies),
        "mean_token_nll": -sum(math.log(p) for p in probs) / len(probs),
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

    all_rows = load_jpeg_manifest(args.manifest)
    rows_to_process, smoke_mode = select_rows(all_rows, args.image_id, args.severity)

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
    processed_keys = set()

    for row in rows_to_process:
        image_id = row["image_id"]
        question_id = row["question_id"]
        question = row["question"]
        ground_truth = row["ground_truth"]
        severity = row["severity"]
        jpeg_quality = int(row["jpeg_quality"])
        jpeg_subsampling = int(row["jpeg_subsampling"])
        jpeg_optimize = parse_bool_str(row["jpeg_optimize"])
        jpeg_progressive = parse_bool_str(row["jpeg_progressive"])
        image_path = Path(row["output_image_path"])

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
                f"Validation failed for image_id={image_id} "
                f"question_id={question_id} severity={severity}: {exc}"
            ) from exc

        extra_metrics = derive_extra_metrics(sample_result["per_step"])

        result = {
            "image_id": image_id,
            "question_id": question_id,
            "question": question,
            "ground_truth": ground_truth,
            "corruption": "jpeg_recompression",
            "severity": severity,
            "jpeg_quality": jpeg_quality,
            "jpeg_subsampling": jpeg_subsampling,
            "jpeg_optimize": jpeg_optimize,
            "jpeg_progressive": jpeg_progressive,
            "image_path": str(image_path),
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
            "max_predictive_entropy": extra_metrics["max_predictive_entropy"],
            "mean_token_nll": extra_metrics["mean_token_nll"],
            "num_generated_steps": sample_result["num_generated_steps"],
            "num_non_special_answer_tokens": sample_result["num_non_special_answer_tokens"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        severity_dir = args.output_dir / severity
        severity_dir.mkdir(parents=True, exist_ok=True)
        output_path = severity_dir / f"{image_id}_{question_id}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        summary_rows.append(
            {
                "image_id": image_id,
                "question_id": question_id,
                "question": question,
                "ground_truth": ground_truth,
                "corruption": "jpeg_recompression",
                "severity": severity,
                "jpeg_quality": jpeg_quality,
                "jpeg_subsampling": jpeg_subsampling,
                "jpeg_optimize": jpeg_optimize,
                "jpeg_progressive": jpeg_progressive,
                "generated_answer": result["generated_answer"],
                "mean_generated_token_probability": result["mean_generated_token_probability"],
                "min_generated_token_probability": result["min_generated_token_probability"],
                "mean_predictive_entropy": result["mean_predictive_entropy"],
                "max_predictive_entropy": result["max_predictive_entropy"],
                "mean_token_nll": result["mean_token_nll"],
                "num_generated_steps": result["num_generated_steps"],
                "num_non_special_answer_tokens": result["num_non_special_answer_tokens"],
            }
        )
        processed_keys.add((image_id, question_id, severity))

        print(f"{severity}\t{image_id}\t{question_id}\t{result['generated_answer']}")

    if smoke_mode:
        print(
            f"Smoke test complete: processed 1 condition "
            f"(image_id={args.image_id}, severity={args.severity}). "
            "summary.csv was NOT written or overwritten in smoke-test mode."
        )
        return

    if len(processed_keys) != len(all_rows):
        raise RuntimeError(
            f"Processed {len(processed_keys)} unique conditions; expected "
            f"exactly {len(all_rows)}."
        )

    summary_path = args.output_dir / "summary.csv"
    with open(summary_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)


if __name__ == "__main__":
    main()

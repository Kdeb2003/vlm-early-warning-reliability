"""Derive the frozen uncertainty/risk metric set from the clean pilot JSONs.

Reads the 20 per-sample results in results/clean_pilot/ (raw, frozen clean
inference records), recomputes the answer-level aggregate metrics from
per_step entries using the exact same non-special-token selection rule as
the original pipeline, cross-checks the four already-stored aggregates
against the recomputed values, and adds the two newly frozen derived
metrics (max_predictive_entropy, mean_token_nll). The original JSON files
are never modified.
"""

import argparse
import csv
import json
import math
from pathlib import Path

DEFAULT_INPUT_DIR = Path(__file__).resolve().parent.parent / "results" / "clean_pilot"
DEFAULT_OUTPUT_PATH = (
    Path(__file__).resolve().parent.parent / "results" / "clean_analysis" / "uncertainty_metrics.csv"
)

STORED_METRIC_KEYS = [
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "num_non_special_answer_tokens",
]

OUTPUT_COLUMNS = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "generated_answer",
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
    "num_non_special_answer_tokens",
]

FLOAT_TOLERANCE = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing the clean pilot per-sample JSON files (default: results/clean_pilot).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to write the derived metrics CSV (default: results/clean_analysis/uncertainty_metrics.csv).",
    )
    return parser.parse_args()


def find_sample_json_files(input_dir: Path) -> list:
    files = sorted(
        p for p in input_dir.glob("*.json")
        if p.name != "summary.csv"
    )
    return files


def derive_metrics_for_sample(data: dict, source_path: Path) -> dict:
    per_step = data["per_step"]
    non_special_steps = [step for step in per_step if not step["is_special_token"]]

    if not non_special_steps:
        raise ValueError(
            f"{source_path}: no non-special generated answer tokens found; "
            "cannot compute aggregate metrics."
        )

    probs = [step["generated_token_probability"] for step in non_special_steps]
    entropies = [step["predictive_entropy"] for step in non_special_steps]

    mean_generated_token_probability = sum(probs) / len(probs)
    min_generated_token_probability = min(probs)
    mean_predictive_entropy = sum(entropies) / len(entropies)
    max_predictive_entropy = max(entropies)
    mean_token_nll = -sum(math.log(p) for p in probs) / len(probs)
    num_non_special_answer_tokens = len(non_special_steps)

    recomputed = {
        "mean_generated_token_probability": mean_generated_token_probability,
        "min_generated_token_probability": min_generated_token_probability,
        "mean_predictive_entropy": mean_predictive_entropy,
        "num_non_special_answer_tokens": num_non_special_answer_tokens,
    }

    for key in STORED_METRIC_KEYS:
        stored_value = data[key]
        recomputed_value = recomputed[key]
        if isinstance(stored_value, int) and isinstance(recomputed_value, int):
            matches = stored_value == recomputed_value
        else:
            matches = math.isclose(
                float(stored_value), float(recomputed_value),
                rel_tol=FLOAT_TOLERANCE, abs_tol=FLOAT_TOLERANCE,
            )
        if not matches:
            raise ValueError(
                f"{source_path}: recomputed '{key}' = {recomputed_value} does not "
                f"match stored value = {stored_value} (tolerance={FLOAT_TOLERANCE}). "
                "The token-selection rule used here diverges from the original "
                "pipeline; stopping rather than reporting an inconsistent metric."
            )

    return {
        "image_id": data["image_id"],
        "question_id": data["question_id"],
        "question": data["question"],
        "ground_truth": data["ground_truth"],
        "generated_answer": data["generated_answer"],
        "mean_generated_token_probability": mean_generated_token_probability,
        "min_generated_token_probability": min_generated_token_probability,
        "mean_predictive_entropy": mean_predictive_entropy,
        "max_predictive_entropy": max_predictive_entropy,
        "mean_token_nll": mean_token_nll,
        "num_non_special_answer_tokens": num_non_special_answer_tokens,
    }


def main() -> None:
    args = parse_args()

    sample_files = find_sample_json_files(args.input_dir)
    if not sample_files:
        raise FileNotFoundError(f"No sample JSON files found in {args.input_dir}.")

    rows = []
    for sample_path in sample_files:
        with open(sample_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        rows.append(derive_metrics_for_sample(data, sample_path))

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Read {len(sample_files)} sample JSON files from {args.input_dir}")
    print(f"Wrote {len(rows)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()

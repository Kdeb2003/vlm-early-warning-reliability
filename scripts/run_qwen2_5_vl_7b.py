"""Controlled Qwen2.5-VL-7B inference over the frozen 260-condition pilot.

Second-model replication of the finalized Qwen2.5-VL-3B experiment:
20 clean GQA samples + 4 corruption families (blur, darkness, Gaussian noise,
JPEG recompression) x 3 severities x 20 samples = 260 conditions.

Nothing scientific is reimplemented here. The frozen 3B code is imported
and called unmodified:
  - process_sample()            scripts/run_clean_pilot.py
        prompt formatting, processor/image preprocessing, greedy generation,
        generated token == argmax(processed outputs.scores) at EVERY step
        (including special/EOS steps), raw-outputs.logits float32
        probabilities and natural-log entropy, special-token handling
  - derive_extra_metrics()      scripts/run_blur_pilot.py
        max_predictive_entropy, mean_token_nll
  - load_manifest()             scripts/run_clean_pilot.py   (clean manifest)
  - load_{blur,dark,noise,jpeg}_manifest()   the four family runners
        row counts, severities, frozen corruption parameters, file existence,
        file suffix and magic bytes
  - check_output_logits_supported(), load_config(), resolve_dtype()
  - normalize_answer()          scripts/analyze_blur_trajectories.py
        frozen Analysis B normalization (lowercase, strip, delete
        string.punctuation, collapse whitespace; exact comparison)

Differences from the 3B runners are limited to: the 7B model id and pinned
revision (configs/qwen2_5_vl_7b.yaml), use of the WORK Hugging Face cache via
the environment (offline), the output location results/qwen2_5_vl_7b/,
checksum verification of every input image, additive provenance/correctness
fields in each JSON, and conservative resume. The checkpoint's inherited
generation config (repetition_penalty=1.05) is NOT overridden, exactly as in
the 3B runs.

Modes:
  --preflight   CPU/read-only: validates all manifests, images, checksums and
                the 260-condition plan. Loads no model weights.
  (default)     preflight validation, then load processor + model ONCE and
                run every condition that does not already have a valid result.

Must be run from the repository root (the frozen manifests use repo-relative
image paths, exactly as in the 3B runs).
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import socket
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from analyze_blur_trajectories import normalize_answer
from run_blur_pilot import SUMMARY_COLUMNS as BLUR_SUMMARY_COLUMNS
from run_blur_pilot import derive_extra_metrics, load_blur_manifest
from run_clean_inference import load_config, resolve_dtype
from run_clean_pilot import SUMMARY_COLUMNS as CLEAN_SUMMARY_COLUMNS
from run_clean_pilot import load_manifest as load_clean_manifest
from run_clean_pilot import process_sample
from run_clean_uncertainty import check_output_logits_supported
from run_dark_pilot import SUMMARY_COLUMNS as DARK_SUMMARY_COLUMNS
from run_dark_pilot import load_dark_manifest
from run_jpeg_pilot import SUMMARY_COLUMNS as JPEG_SUMMARY_COLUMNS
from run_jpeg_pilot import load_jpeg_manifest, parse_bool_str
from run_noise_pilot import SUMMARY_COLUMNS as NOISE_SUMMARY_COLUMNS
from run_noise_pilot import load_noise_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = REPO_ROOT / "configs" / "qwen2_5_vl_7b.yaml"
REFERENCE_3B_CONFIG_PATH = REPO_ROOT / "configs" / "qwen2_5_vl_3b.yaml"
EXPECTED_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
EXPECTED_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
EXPECTED_CHECKPOINT_REPETITION_PENALTY = 1.05
EXPECTED_WEIGHT_SHARDS = 5

DEFAULT_OUTPUT_DIR = Path("results") / "qwen2_5_vl_7b"
RESULT_SCHEMA_VERSION = "qwen2_5_vl_7b_v1"

# Frozen GQA pilot sample, in the frozen clean-manifest order.
FROZEN_IMAGE_IDS = [
    "2401001", "2327964", "2334989", "2406719", "2372563",
    "2372873", "2340293", "2332903", "2384946", "2349790",
    "2370567", "2400861", "2352191", "2353910", "2352009",
    "2385984", "2410522", "2342823", "2353402", "713470",
]
SEVERITIES = ["mild", "medium", "severe"]
EXPECTED_FAMILY_COUNTS = {"clean": 20, "blur": 60, "dark": 60, "noise": 60, "jpeg": 60}
EXPECTED_TOTAL_CONDITIONS = 260
JPEG_MAGIC_BYTES = b"\xff\xd8\xff"

# Mirrors the "normalization" record of the Analysis B validation summaries.
NORMALIZATION_STEPS = [
    "lowercase",
    "strip leading/trailing whitespace",
    "delete string.punctuation",
    "collapse internal whitespace runs to one space",
    "exact normalized-string comparison",
]
GREEDY_VALIDATION = (
    "generated token id == argmax(processed outputs.scores) at every generated "
    "step, including special/EOS steps (enforced by run_clean_pilot.process_sample; "
    "any mismatch stops the run)"
)

# Frozen per-family metadata. Field names and value types match the 3B runners.
FAMILIES = [
    {
        "family": "blur",
        "corruption": "gaussian_blur",
        "manifest": Path("data/pilot/blur_manifest.csv"),
        "loader": load_blur_manifest,
        "params": [("blur_radius", int)],
        "path_column": "image_path",
        "checksum_file": Path("data/pilot/checksums/blur_png_sha256.txt"),
        "subdir": "blur_pilot",
        "summary_columns": BLUR_SUMMARY_COLUMNS,
    },
    {
        "family": "dark",
        "corruption": "brightness_reduction",
        "manifest": Path("data/pilot/dark_manifest.csv"),
        "loader": load_dark_manifest,
        "params": [("brightness_factor", float)],
        "path_column": "image_path",
        "checksum_file": Path("data/pilot/checksums/dark_png_sha256.txt"),
        "subdir": "dark_pilot",
        "summary_columns": DARK_SUMMARY_COLUMNS,
    },
    {
        "family": "noise",
        "corruption": "gaussian_noise",
        "manifest": Path("data/pilot/noise_manifest.csv"),
        "loader": load_noise_manifest,
        "params": [("noise_mean", float), ("noise_std", float), ("noise_seed", str)],
        "path_column": "image_path",
        "checksum_file": Path("data/pilot/checksums/noise_png_sha256.txt"),
        "subdir": "noise_pilot",
        "summary_columns": NOISE_SUMMARY_COLUMNS,
    },
    {
        "family": "jpeg",
        "corruption": "jpeg_recompression",
        "manifest": Path("data/pilot/jpeg_manifest.csv"),
        "loader": load_jpeg_manifest,
        "params": [
            ("jpeg_quality", int),
            ("jpeg_subsampling", int),
            ("jpeg_optimize", parse_bool_str),
            ("jpeg_progressive", parse_bool_str),
        ],
        "path_column": "output_image_path",
        "checksum_file": None,  # verified against the manifest's output_sha256
        "subdir": "jpeg_pilot",
        "summary_columns": JPEG_SUMMARY_COLUMNS,
    },
]
CLEAN_SUBDIR = "clean_pilot"

ALL_SUMMARY_COLUMNS = [
    "condition_index",
    "condition_key",
    "condition_type",
    "corruption_family",
    "corruption",
    "severity",
    "blur_radius",
    "brightness_factor",
    "noise_mean",
    "noise_std",
    "noise_seed",
    "jpeg_quality",
    "jpeg_subsampling",
    "jpeg_optimize",
    "jpeg_progressive",
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "generated_answer",
    "normalized_generated_answer",
    "normalized_ground_truth",
    "is_correct",
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
    "num_generated_steps",
    "num_non_special_answer_tokens",
    "image_sha256",
]


class IntegrityError(RuntimeError):
    """Scientific/integrity mismatch: the run must stop."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clean-manifest", type=Path, required=True,
                        help="Frozen clean GQA pilot manifest (20 rows).")
    parser.add_argument("--clean-image-dir", type=Path, required=True,
                        help="Directory containing the 20 frozen clean <image_id>.jpg files.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="7B result root, relative to the repo root (default: results/qwen2_5_vl_7b).")
    parser.add_argument("--preflight", action="store_true",
                        help="CPU/read-only validation only; no model weights are loaded.")
    parser.add_argument("--preflight-report", type=Path, default=None,
                        help="Where --preflight writes its JSON report "
                             "(default: <output-dir>/preflight/preflight_report.json).")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info() -> dict:
    def run(*args):
        return subprocess.run(
            ["git", "--no-optional-locks", "-C", str(REPO_ROOT), *args],
            capture_output=True, text=True,
        ).stdout.strip()
    return {
        "git_head": run("rev-parse", "HEAD"),
        "git_branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "git_tracked_modifications": run("status", "--porcelain", "--untracked-files=no"),
    }


# --------------------------------------------------------------------- config

def load_and_check_configs() -> dict:
    config = load_config(CONFIG_PATH)
    if config["model_id"] != EXPECTED_MODEL_ID or config["revision"] != EXPECTED_REVISION:
        raise IntegrityError(
            f"{CONFIG_PATH} pins {config['model_id']}@{config['revision']}; expected "
            f"{EXPECTED_MODEL_ID}@{EXPECTED_REVISION}."
        )
    reference = load_config(REFERENCE_3B_CONFIG_PATH)
    if set(config) != set(reference):
        raise IntegrityError(f"7B config keys {sorted(config)} differ from 3B keys {sorted(reference)}.")
    for key in reference:
        if key in ("model_id", "revision"):
            continue
        if config[key] != reference[key]:
            raise IntegrityError(
                f"7B config value for {key!r} differs from the frozen 3B config: "
                f"{config[key]!r} vs {reference[key]!r}."
            )
    return config


# ----------------------------------------------------------------------- plan

def build_plan(clean_manifest: Path, clean_image_dir: Path, output_dir: Path) -> dict:
    """Validate every input and return the deterministic 260-condition plan."""
    if Path.cwd().resolve() != REPO_ROOT:
        raise IntegrityError(f"Must run from the repo root {REPO_ROOT}; cwd is {Path.cwd()}.")

    checks = []

    # Clean records: frozen manifest, frozen order.
    clean_rows = load_clean_manifest(clean_manifest, EXPECTED_FAMILY_COUNTS["clean"])
    clean_ids = [row["image_id"] for row in clean_rows]
    if clean_ids != FROZEN_IMAGE_IDS:
        raise IntegrityError(f"Clean manifest image_id order {clean_ids} != frozen order {FROZEN_IMAGE_IDS}.")
    clean_by_id = {row["image_id"]: row for row in clean_rows}
    checks.append("clean manifest: 20 rows, image_ids equal the frozen list in frozen order")

    # Clean-image reference hashes: the committed JPEG manifest's source_sha256.
    with open(REPO_ROOT / "data/pilot/jpeg_manifest.csv", newline="", encoding="utf-8") as f:
        jpeg_rows_raw = list(csv.DictReader(f))
    clean_reference_sha = {}
    for row in jpeg_rows_raw:
        prev = clean_reference_sha.setdefault(row["image_id"], row["source_sha256"])
        if prev != row["source_sha256"]:
            raise IntegrityError(f"Inconsistent source_sha256 for image_id={row['image_id']} in jpeg manifest.")
    if set(clean_reference_sha) != set(FROZEN_IMAGE_IDS):
        raise IntegrityError("jpeg manifest source_sha256 does not cover exactly the 20 frozen image_ids.")

    conditions = []

    for row in clean_rows:
        image_path = clean_image_dir / f"{row['image_id']}.jpg"
        if not image_path.is_file():
            raise IntegrityError(f"Clean image missing: {image_path}")
        with open(image_path, "rb") as f:
            if f.read(len(JPEG_MAGIC_BYTES)) != JPEG_MAGIC_BYTES:
                raise IntegrityError(f"Clean image is not a JPEG: {image_path}")
        digest = sha256_file(image_path)
        if digest != clean_reference_sha[row["image_id"]]:
            raise IntegrityError(
                f"Clean image {image_path} sha256 {digest} != jpeg manifest source_sha256 "
                f"{clean_reference_sha[row['image_id']]}."
            )
        conditions.append({
            "condition_type": "clean",
            "family": "clean",
            "corruption": None,
            "severity": "clean",
            "params": {},
            "image_id": row["image_id"],
            "question_id": row["question_id"],
            "question": row["question"],
            "ground_truth": row["ground_truth"],
            "image_path": image_path,
            "image_path_str": str(image_path),
            "image_sha256": digest,
            "output_relpath": Path(CLEAN_SUBDIR) / f"{row['image_id']}_{row['question_id']}.json",
        })
    checks.append("clean images: 20 JPEGs exist; sha256 == jpeg_manifest source_sha256")

    for spec in FAMILIES:
        rows = spec["loader"](spec["manifest"])  # frozen 3B validation, unmodified
        family = spec["family"]

        if spec["checksum_file"] is not None:
            stored = {}
            for line in (REPO_ROOT / spec["checksum_file"]).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                digest, name = line.split(maxsplit=1)
                if name in stored:
                    raise IntegrityError(f"Duplicate entry {name} in {spec['checksum_file']}.")
                stored[name] = digest
            manifest_paths = {row[spec["path_column"]] for row in rows}
            if set(stored) != manifest_paths:
                raise IntegrityError(f"{spec['checksum_file']} entries do not match {spec['manifest']} image paths.")

        for row in rows:
            image_id = row["image_id"]
            clean = clean_by_id.get(image_id)
            if clean is None:
                raise IntegrityError(f"{family}: image_id {image_id} is not in the frozen clean set.")
            for field in ("question_id", "question", "ground_truth"):
                if row[field] != clean[field]:
                    raise IntegrityError(
                        f"{family} {image_id} {row['severity']}: {field}={row[field]!r} "
                        f"!= clean manifest {clean[field]!r}."
                    )
            if family == "jpeg":
                if row["source_sha256"] != clean_reference_sha[image_id] or \
                        Path(row["source_image_path"]).name != f"{image_id}.jpg":
                    raise IntegrityError(f"jpeg {image_id} {row['severity']}: source image metadata mismatch.")

            rel_path = row[spec["path_column"]]
            image_path = Path(rel_path)
            digest = sha256_file(image_path)
            expected = stored[rel_path] if spec["checksum_file"] is not None else row["output_sha256"]
            if digest != expected:
                raise IntegrityError(
                    f"{family} {image_id} {row['severity']}: sha256 {digest} != stored {expected} ({rel_path})."
                )

            params = {name: convert(row[name]) for name, convert in spec["params"]}
            conditions.append({
                "condition_type": "corrupted",
                "family": family,
                "corruption": spec["corruption"],
                "severity": row["severity"],
                "params": params,
                "image_id": image_id,
                "question_id": row["question_id"],
                "question": row["question"],
                "ground_truth": row["ground_truth"],
                "image_path": image_path,
                "image_path_str": str(image_path),
                "image_sha256": digest,
                "output_relpath": Path(spec["subdir"]) / row["severity"] / f"{image_id}_{row['question_id']}.json",
            })
        checks.append(
            f"{family}: frozen 3B manifest validation passed; 60 images sha256-verified against "
            f"{spec['checksum_file'] or 'manifest output_sha256'}; question/ground truth aligned with clean manifest"
        )

    # Global plan checks.
    for index, cond in enumerate(conditions):
        cond["index"] = index
        cond["key"] = f"{cond['family']}/{cond['severity']}/{cond['image_id']}_{cond['question_id']}"
    keys = [c["key"] for c in conditions]
    if len(set(keys)) != len(keys):
        raise IntegrityError("Duplicate condition keys in plan.")
    expected_keys = {f"clean/clean/{r['image_id']}_{r['question_id']}" for r in clean_rows}
    for spec in FAMILIES:
        for sev in SEVERITIES:
            for r in clean_rows:
                expected_keys.add(f"{spec['family']}/{sev}/{r['image_id']}_{r['question_id']}")
    if set(keys) != expected_keys:
        raise IntegrityError(
            f"Plan keys differ from the expected 260: missing={sorted(expected_keys - set(keys))[:5]} "
            f"extra={sorted(set(keys) - expected_keys)[:5]}"
        )
    family_counts = Counter(c["family"] for c in conditions)
    if dict(family_counts) != EXPECTED_FAMILY_COUNTS or len(conditions) != EXPECTED_TOTAL_CONDITIONS:
        raise IntegrityError(f"Unexpected family counts {dict(family_counts)} (total {len(conditions)}).")
    severity_counts = Counter((c["family"], c["severity"]) for c in conditions)
    for spec in FAMILIES:
        for sev in SEVERITIES:
            if severity_counts[(spec["family"], sev)] != 20:
                raise IntegrityError(f"{spec['family']}/{sev} has {severity_counts[(spec['family'], sev)]} rows.")
    output_paths = [c["output_relpath"] for c in conditions]
    if len(set(output_paths)) != len(output_paths):
        raise IntegrityError("Duplicate output paths in plan.")
    checks.append("plan: 260 unique condition keys == expected set; 20 per family/severity; unique output paths")

    plan_sha256 = hashlib.sha256(
        "\n".join(f"{c['key']}|{c['image_sha256']}" for c in conditions).encode("utf-8")
    ).hexdigest()

    return {
        "conditions": conditions,
        "checks": checks,
        "plan_sha256": plan_sha256,
        "family_counts": dict(family_counts),
        "severity_counts": {f"{f}/{s}": n for (f, s), n in sorted(severity_counts.items())},
    }


# ------------------------------------------------------------- result records

def expected_generation_kwargs(config: dict) -> dict:
    return {
        "do_sample": config["do_sample"],
        "num_beams": config["num_beams"],
        "max_new_tokens": config["max_new_tokens"],
        "return_dict_in_generate": True,
        "output_scores": True,
        "output_logits": True,
    }


def build_result(cond: dict, config: dict, sample: dict, extra: dict, provenance: dict) -> dict:
    """3B-compatible field layout (same names/order), then additive 7B fields."""
    result = {
        "image_id": cond["image_id"],
        "question_id": cond["question_id"],
        "question": cond["question"],
        "ground_truth": cond["ground_truth"],
    }
    if cond["condition_type"] == "corrupted":
        result["corruption"] = cond["corruption"]
        result["severity"] = cond["severity"]
        result.update(cond["params"])
        result["image_path"] = cond["image_path_str"]
    result.update({
        "generated_answer": sample["generated_answer"],
        "model_id": config["model_id"],
        "model_revision": config["revision"],
        "dtype": config["dtype"],
        "do_sample": config["do_sample"],
        "num_beams": config["num_beams"],
        "max_new_tokens": config["max_new_tokens"],
        "entropy_log_base": "natural",
        "entropy_unit": "nats",
        "generated_token_ids": sample["generated_token_ids"],
        "per_step": sample["per_step"],
        "excluded_special_token_steps": sample["excluded_special_token_steps"],
        "mean_generated_token_probability": sample["mean_generated_token_probability"],
        "min_generated_token_probability": sample["min_generated_token_probability"],
        "mean_predictive_entropy": sample["mean_predictive_entropy"],
        "max_predictive_entropy": extra["max_predictive_entropy"],
        "mean_token_nll": extra["mean_token_nll"],
        "num_generated_steps": sample["num_generated_steps"],
        "num_non_special_answer_tokens": sample["num_non_special_answer_tokens"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    # ---- additive 7B fields ----
    normalized_prediction = normalize_answer(sample["generated_answer"])
    normalized_ground_truth = normalize_answer(cond["ground_truth"])
    result.update({
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "condition_index": cond["index"],
        "condition_key": cond["key"],
        "condition_type": cond["condition_type"],
        "corruption_family": cond["family"],
        "condition_severity": cond["severity"],
        "corruption_parameters": cond["params"],
        "input_image_path": cond["image_path_str"],
        "image_sha256": cond["image_sha256"],
        "normalized_generated_answer": normalized_prediction,
        "normalized_ground_truth": normalized_ground_truth,
        "is_correct": normalized_prediction == normalized_ground_truth,
        "normalization": NORMALIZATION_STEPS,
        "generation_kwargs": expected_generation_kwargs(config),
        "checkpoint_generation_config": provenance["checkpoint_generation_config"],
        "greedy_validation": GREEDY_VALIDATION,
        "prompt_template": config["prompt_template"],
        "run_provenance": provenance["run"],
    })
    return result


def validate_existing_result(path: Path, cond: dict, config: dict) -> dict:
    """Return the parsed result if it is a complete, valid record for exactly
    this condition/model/revision; raise IntegrityError otherwise."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise IntegrityError(f"{path}: unreadable or malformed JSON ({exc}).") from exc
    if not isinstance(data, dict):
        raise IntegrityError(f"{path}: JSON root is not an object.")

    def require(field, expected):
        if field not in data:
            raise IntegrityError(f"{path}: missing field {field!r}.")
        if data[field] != expected:
            raise IntegrityError(f"{path}: {field}={data[field]!r}, expected {expected!r}.")

    require("result_schema_version", RESULT_SCHEMA_VERSION)
    require("model_id", EXPECTED_MODEL_ID)
    require("model_revision", EXPECTED_REVISION)
    require("dtype", config["dtype"])
    require("do_sample", config["do_sample"])
    require("num_beams", config["num_beams"])
    require("max_new_tokens", config["max_new_tokens"])
    require("entropy_log_base", "natural")
    require("entropy_unit", "nats")
    require("generation_kwargs", expected_generation_kwargs(config))
    require("prompt_template", config["prompt_template"])
    require("image_id", cond["image_id"])
    require("question_id", cond["question_id"])
    require("question", cond["question"])
    require("ground_truth", cond["ground_truth"])
    require("condition_key", cond["key"])
    require("condition_index", cond["index"])
    require("condition_type", cond["condition_type"])
    require("corruption_family", cond["family"])
    require("condition_severity", cond["severity"])
    require("corruption_parameters", cond["params"])
    require("input_image_path", cond["image_path_str"])
    require("image_sha256", cond["image_sha256"])
    if cond["condition_type"] == "corrupted":
        require("corruption", cond["corruption"])
        require("severity", cond["severity"])
        require("image_path", cond["image_path_str"])
        for name, value in cond["params"].items():
            require(name, value)

    # Internal consistency of the stored per-step record.
    per_step = data.get("per_step")
    token_ids = data.get("generated_token_ids")
    if not isinstance(per_step, list) or not per_step or not isinstance(token_ids, list):
        raise IntegrityError(f"{path}: per_step/generated_token_ids missing or empty.")
    if len(per_step) != len(token_ids) or data.get("num_generated_steps") != len(token_ids):
        raise IntegrityError(f"{path}: step count mismatch.")
    for i, step in enumerate(per_step):
        if step.get("step_index") != i or step.get("token_id") != token_ids[i]:
            raise IntegrityError(f"{path}: per_step[{i}] does not match generated_token_ids.")
        for key in ("generated_token_probability", "predictive_entropy"):
            if not isinstance(step.get(key), float) or not math.isfinite(step[key]):
                raise IntegrityError(f"{path}: per_step[{i}].{key} is not a finite float.")
    special_steps = [s["step_index"] for s in per_step if s.get("is_special_token")]
    if data.get("excluded_special_token_steps") != special_steps:
        raise IntegrityError(f"{path}: excluded_special_token_steps inconsistent with per_step.")
    non_special = [s for s in per_step if not s["is_special_token"]]
    if not non_special:
        raise IntegrityError(f"{path}: no non-special answer tokens.")
    probs = [s["generated_token_probability"] for s in non_special]
    ents = [s["predictive_entropy"] for s in non_special]
    extra = derive_extra_metrics(per_step)
    recomputed = {
        "mean_generated_token_probability": sum(probs) / len(probs),
        "min_generated_token_probability": min(probs),
        "mean_predictive_entropy": sum(ents) / len(ents),
        "max_predictive_entropy": extra["max_predictive_entropy"],
        "mean_token_nll": extra["mean_token_nll"],
        "num_non_special_answer_tokens": len(non_special),
    }
    for field, value in recomputed.items():
        require(field, value)

    if not isinstance(data.get("generated_answer"), str):
        raise IntegrityError(f"{path}: generated_answer is not a string.")
    norm_pred = normalize_answer(data["generated_answer"])
    norm_gt = normalize_answer(cond["ground_truth"])
    require("normalized_generated_answer", norm_pred)
    require("normalized_ground_truth", norm_gt)
    require("is_correct", norm_pred == norm_gt)
    return data


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------- output-dir checks

def scan_output_dir(output_dir: Path, plan: dict) -> None:
    """STOP on leftover temp files or unexpected JSON files in result areas."""
    if not output_dir.exists():
        return
    stray_tmp = sorted(str(p) for p in output_dir.rglob("*.tmp"))
    if stray_tmp:
        raise IntegrityError(
            f"Leftover temporary files from an interrupted write: {stray_tmp}. "
            "Inspect and remove them manually before resuming."
        )
    expected = {output_dir / c["output_relpath"] for c in plan["conditions"]}
    result_dirs = [output_dir / CLEAN_SUBDIR] + [output_dir / s["subdir"] for s in FAMILIES]
    unexpected = sorted(
        str(p) for d in result_dirs if d.exists() for p in d.rglob("*.json") if p not in expected
    )
    if unexpected:
        raise IntegrityError(f"Unexpected JSON files in 7B result directories: {unexpected[:10]}")


def csv_text(columns: list, rows: list) -> str:
    """Same csv.DictWriter defaults (CRLF line terminator) as the 3B runners."""
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()


def write_or_verify(path: Path, text: str) -> str:
    if path.exists():
        with open(path, "r", encoding="utf-8", newline="") as f:
            existing = f.read()
        if existing != text:
            raise IntegrityError(f"{path} exists with different content; refusing to overwrite.")
        return "verified-unchanged"
    atomic_write_text(path, text)
    return "written"


def write_summaries(output_dir: Path, plan: dict, config: dict) -> dict:
    records = []
    for cond in plan["conditions"]:
        records.append((cond, validate_existing_result(output_dir / cond["output_relpath"], cond, config)))
    if len(records) != EXPECTED_TOTAL_CONDITIONS:
        raise IntegrityError(f"Expected {EXPECTED_TOTAL_CONDITIONS} results, have {len(records)}.")

    status = {}
    groups = [("clean", CLEAN_SUBDIR, CLEAN_SUMMARY_COLUMNS)] + [
        (s["family"], s["subdir"], s["summary_columns"]) for s in FAMILIES
    ]
    for family, subdir, columns in groups:
        rows = [{col: data[col] for col in columns} for cond, data in records if cond["family"] == family]
        path = output_dir / subdir / "summary.csv"
        status[str(path)] = write_or_verify(path, csv_text(columns, rows))

    all_rows = []
    for cond, data in records:
        row = {col: data.get(col, "") for col in ALL_SUMMARY_COLUMNS}
        row["corruption"] = data.get("corruption", "none")
        row["severity"] = cond["severity"]
        all_rows.append(row)
    path = output_dir / "summary_all_conditions.csv"
    status[str(path)] = write_or_verify(path, csv_text(ALL_SUMMARY_COLUMNS, all_rows))
    correct = sum(1 for _, d in records if d["is_correct"])
    print(f"SUMMARIES {json.dumps(status)}; accuracy {correct}/{len(records)}", flush=True)
    return status


# ----------------------------------------------------------------- preflight

def run_preflight(args, config: dict, plan: dict, output_dir: Path) -> None:
    existing_results = [
        str(output_dir / c["output_relpath"]) for c in plan["conditions"]
        if (output_dir / c["output_relpath"]).exists()
    ]
    conds = plan["conditions"]
    report = {
        "preflight": "qwen2_5_vl_7b 260-condition plan (CPU/read-only; no model weights loaded)",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        **git_info(),
        "model_id": config["model_id"],
        "model_revision": config["revision"],
        "config": str(CONFIG_PATH.relative_to(REPO_ROOT)),
        "config_matches_3b_except_model_id_and_revision": True,
        "clean_manifest": str(args.clean_manifest),
        "clean_image_dir": str(args.clean_image_dir),
        "output_dir": str(output_dir),
        "total_conditions": len(conds),
        "family_counts": plan["family_counts"],
        "severity_counts": plan["severity_counts"],
        "checks_passed": plan["checks"],
        "ordering": (
            "clean (frozen clean-manifest order), then blur, dark, noise, jpeg; "
            "each family in committed manifest row order"
        ),
        "first_condition": conds[0]["key"],
        "last_condition": conds[-1]["key"],
        "plan_sha256": plan["plan_sha256"],
        "existing_final_results": len(existing_results),
    }
    report_path = args.preflight_report or (output_dir / "preflight" / "preflight_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2) + "\n"
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if previous.get("plan_sha256") != plan["plan_sha256"]:
            raise IntegrityError(f"{report_path} has a different plan_sha256; refusing to overwrite.")
        print(f"Existing preflight report kept (same plan_sha256): {report_path}")
    else:
        atomic_write_text(report_path, text)
        print(f"Preflight report written: {report_path}")
    print(text)


# ----------------------------------------------------------------- inference

def run_inference(args, config: dict, plan: dict, output_dir: Path) -> None:
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise IntegrityError("HF_HUB_OFFLINE=1 is required for the production run.")
    hub_cache = os.environ.get("HF_HUB_CACHE")
    if not hub_cache:
        raise IntegrityError("HF_HUB_CACHE must point at the verified WORK cache.")
    snapshot = (Path(hub_cache) / "models--Qwen--Qwen2.5-VL-7B-Instruct" / "snapshots" / EXPECTED_REVISION)
    shards = sorted(snapshot.glob("model-*-of-*.safetensors"))
    if len(shards) != EXPECTED_WEIGHT_SHARDS or not (snapshot / "model.safetensors.index.json").exists():
        raise IntegrityError(f"Pinned snapshot incomplete or missing: {snapshot}")

    report_path = output_dir / "preflight" / "preflight_report.json"
    if report_path.exists():
        committed = json.loads(report_path.read_text(encoding="utf-8"))
        if committed.get("plan_sha256") != plan["plan_sha256"]:
            raise IntegrityError(
                f"plan_sha256 {plan['plan_sha256']} != committed preflight {committed.get('plan_sha256')}."
            )

    check_output_logits_supported()

    # Resume classification BEFORE loading the model: every existing file must be valid.
    todo, skipped = [], []
    for cond in plan["conditions"]:
        path = output_dir / cond["output_relpath"]
        if path.exists():
            validate_existing_result(path, cond, config)
            skipped.append(cond["key"])
        else:
            todo.append(cond)
    print(f"RESUME: {len(skipped)} valid existing results will be skipped; {len(todo)} to run.", flush=True)

    run_record = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "node": os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
        **git_info(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__,
        "hf_hub_cache": hub_cache,
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        "snapshot_path": str(snapshot),
        "runner": "scripts/run_qwen2_5_vl_7b.py",
        "plan_sha256": plan["plan_sha256"],
        "skipped_existing": skipped,
    }
    log_dir = output_dir / "run_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"run_{run_record['started_utc'].replace(':', '').replace('+0000', 'Z')}_{run_record['slurm_job_id']}.json"

    if not todo:
        print("All 260 conditions already have valid results; no model load needed.", flush=True)
    else:
        processor = AutoProcessor.from_pretrained(config["model_id"], revision=config["revision"])
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config["model_id"],
            revision=config["revision"],
            dtype=resolve_dtype(config["dtype"]),
            device_map="auto",
        )
        model.eval()
        penalty = model.generation_config.repetition_penalty
        if penalty != EXPECTED_CHECKPOINT_REPETITION_PENALTY:
            raise IntegrityError(
                f"Checkpoint repetition_penalty={penalty}; expected the inherited "
                f"{EXPECTED_CHECKPOINT_REPETITION_PENALTY} (as in the 3B runs)."
            )
        run_record["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        run_record["model_param_dtype"] = str(next(model.parameters()).dtype)
        provenance = {
            "checkpoint_generation_config": model.generation_config.to_diff_dict(),
            "run": {k: run_record[k] for k in (
                "slurm_job_id", "node", "git_head", "git_branch", "python_executable",
                "python_version", "torch_version", "transformers_version", "hf_hub_cache",
                "snapshot_path", "runner", "gpu_name", "model_param_dtype")},
        }
        atomic_write_text(log_path, json.dumps(run_record, indent=2) + "\n")

        for n, cond in enumerate(todo, 1):
            out_path = output_dir / cond["output_relpath"]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.exists():
                raise IntegrityError(f"{out_path} appeared during the run; refusing to overwrite.")
            try:
                sample = process_sample(
                    processor=processor,
                    model=model,
                    prompt_template=config["prompt_template"],
                    do_sample=config["do_sample"],
                    num_beams=config["num_beams"],
                    max_new_tokens=config["max_new_tokens"],
                    image_path=cond["image_path"],
                    question=cond["question"],
                )
            except Exception as exc:
                print(f"FATAL condition={cond['key']} index={cond['index']} image={cond['image_path_str']}: {exc}",
                      file=sys.stderr, flush=True)
                raise
            extra = derive_extra_metrics(sample["per_step"])
            result = build_result(cond, config, sample, extra, provenance)
            atomic_write_text(out_path, json.dumps(result, indent=2))
            validate_existing_result(out_path, cond, config)  # read-back self-check
            print(
                f"[{n}/{len(todo)}] {cond['key']}\t{result['generated_answer']!r}\t"
                f"correct={result['is_correct']}",
                flush=True,
            )
        del model

    run_record["summaries"] = write_summaries(output_dir, plan, config)
    run_record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    run_record["completed_conditions"] = EXPECTED_TOTAL_CONDITIONS
    atomic_write_text(log_path, json.dumps(run_record, indent=2) + "\n")
    print("RUN COMPLETE: 260/260 conditions have valid results.", flush=True)


def main() -> None:
    args = parse_args()
    os.chdir(REPO_ROOT)
    output_dir = args.output_dir
    if output_dir.is_absolute() or ".." in output_dir.parts:
        raise IntegrityError("--output-dir must be a relative path inside the repository.")
    for protected in ("clean_pilot", "blur_pilot", "dark_pilot", "noise_pilot", "jpeg_pilot"):
        if output_dir == Path("results") / protected or Path("results") / protected in output_dir.parents:
            raise IntegrityError(f"Refusing to write into the 3B result directory results/{protected}.")

    config = load_and_check_configs()
    plan = build_plan(args.clean_manifest, args.clean_image_dir, output_dir)
    scan_output_dir(output_dir, plan)
    print(f"PLAN OK: {len(plan['conditions'])} conditions, plan_sha256={plan['plan_sha256']}", flush=True)

    if args.preflight:
        run_preflight(args, config, plan, output_dir)
        return
    run_inference(args, config, plan, output_dir)


if __name__ == "__main__":
    try:
        main()
    except IntegrityError as exc:
        print(f"INTEGRITY STOP: {exc}", file=sys.stderr, flush=True)
        sys.exit(3)

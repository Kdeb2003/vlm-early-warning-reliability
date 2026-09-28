"""Build the canonical condition-level Qwen2.5-VL-3B <-> 7B paired dataset.

Pairs the frozen 260-condition 3B results with the 260-condition 7B
production results (Slurm job 4395167) one row per condition. This is data
construction and validation only: no aggregate, comparison or
interpretation is computed.

Inputs (all must be tracked by git and unmodified):
    results/clean_pilot/*.json, results/{blur,dark,noise,jpeg}_pilot/<sev>/*.json   3B
    results/qwen2_5_vl_7b/{clean,blur,dark,noise,jpeg}_pilot/...                       7B
    results/clean_pilot/summary.csv            frozen clean condition order
    data/pilot/{blur,dark,noise,jpeg}_manifest.csv   frozen corruption plan/order
    data/pilot/checksums/*_png_sha256.txt      input-image checksum records
    results/clean_analysis/uncertainty_metrics.csv   3B clean max entropy / NLL
    results/{blur,dark,noise,jpeg}_analysis/trajectory_long.csv   cross-check only
    results/qwen2_5_vl_7b/summary_all_conditions.csv               cross-check only

Frozen decisions:
  - Metric values are the stored committed values. For 3B clean,
    max_predictive_entropy and mean_token_nll come from
    results/clean_analysis/uncertainty_metrics.csv. Metrics are recomputed from
    per_step only to validate (absolute tolerance 1e-12; Python 3.12's
    compensated float sum() and libm rounding cause <=2-ULP differences).
  - Correctness uses the frozen Analysis B normalize_answer (lowercase, strip,
    delete string.punctuation, collapse whitespace, exact equality). 3B
    correctness is derived here; 7B stored correctness fields are validated.
  - Canonical key: (family, severity, image_id, question_id), written as
    "family/severity/image_id/question_id"; clean is ("clean", "clean", ...).
  - Row order is the production plan: clean (frozen clean order), then blur,
    dark, noise, jpeg, each in committed manifest row order. It must equal the
    7B condition_index order.

Outputs (results/3b_7b_comparison/):
    paired_conditions.csv     260 rows (required)
    paired_conditions.jsonl   same rows with native JSON types
    PAIRING_VALIDATION.md     metric-source and validation record

Any failed check raises PairingError; no row is ever dropped. With --check,
nothing is written and the existing outputs must equal a fresh build.

Run from the repository root:
    python scripts/build_3b_7b_paired_dataset.py [--check]
"""

import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

from analyze_blur_trajectories import normalize_answer
from derive_clean_uncertainty_metrics import derive_metrics_for_sample

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path("results/3b_7b_comparison")
CSV_NAME = "paired_conditions.csv"
JSONL_NAME = "paired_conditions.jsonl"
REPORT_NAME = "PAIRING_VALIDATION.md"

MODELS = {
    "3b": {
        "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
        "revision": "c747f21f03e7d0792c30766310bd7d8de17eeeb3",
        "root": Path("results"),
    },
    "7b": {
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "revision": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "root": Path("results/qwen2_5_vl_7b"),
    },
}
PRODUCTION_JOB_ID = "4395167"

CLEAN_ORDER_CSV = Path("results/clean_pilot/summary.csv")
CLEAN_METRICS_CSV = Path("results/clean_analysis/uncertainty_metrics.csv")
SUMMARY_7B_CSV = Path("results/qwen2_5_vl_7b/summary_all_conditions.csv")
JPEG_MANIFEST = Path("data/pilot/jpeg_manifest.csv")


def parse_bool_str(value: str) -> bool:
    if value not in ("True", "False"):
        raise ValueError(f"expected 'True' or 'False', got {value!r}")
    return value == "True"


# Frozen families in production order. Parameter names/types match the 3B
# runners and the 7B runner (scripts/run_qwen2_5_vl_7b.py FAMILIES).
FAMILIES = [
    {
        "family": "blur",
        "corruption": "gaussian_blur",
        "manifest": Path("data/pilot/blur_manifest.csv"),
        "params": [("blur_radius", int)],
        "path_column": "image_path",
        "checksum_file": Path("data/pilot/checksums/blur_png_sha256.txt"),
        "analysis_long": Path("results/blur_analysis/trajectory_long.csv"),
    },
    {
        "family": "dark",
        "corruption": "brightness_reduction",
        "manifest": Path("data/pilot/dark_manifest.csv"),
        "params": [("brightness_factor", float)],
        "path_column": "image_path",
        "checksum_file": Path("data/pilot/checksums/dark_png_sha256.txt"),
        "analysis_long": Path("results/dark_analysis/trajectory_long.csv"),
    },
    {
        "family": "noise",
        "corruption": "gaussian_noise",
        "manifest": Path("data/pilot/noise_manifest.csv"),
        "params": [("noise_mean", float), ("noise_std", float), ("noise_seed", str)],
        "path_column": "image_path",
        "checksum_file": Path("data/pilot/checksums/noise_png_sha256.txt"),
        "analysis_long": Path("results/noise_analysis/trajectory_long.csv"),
    },
    {
        "family": "jpeg",
        "corruption": "jpeg_recompression",
        "manifest": JPEG_MANIFEST,
        "params": [
            ("jpeg_quality", int),
            ("jpeg_subsampling", int),
            ("jpeg_optimize", parse_bool_str),
            ("jpeg_progressive", parse_bool_str),
        ],
        "path_column": "output_image_path",
        "checksum_file": None,  # manifest output_sha256
        "analysis_long": Path("results/jpeg_analysis/trajectory_long.csv"),
    },
]
SEVERITIES = ["mild", "medium", "severe"]
CONDITIONS_PER_CELL = 20
EXPECTED_TOTAL = 260
ALL_PARAMS = [name for spec in FAMILIES for name, _ in spec["params"]]

METRICS = [
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
    "num_non_special_answer_tokens",
]
FLOAT_METRICS = METRICS[:-1]
# Stored in every result JSON; the other two are absent from 3B clean JSONs.
ALWAYS_STORED_METRICS = [
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "num_non_special_answer_tokens",
]
VALIDATION_ABS_TOLERANCE = 1e-12

IDENTITY_COLUMNS = [
    "condition_index",
    "condition_key",
    "family",
    "severity",
    "corruption",
    "image_id",
    "question_id",
    "question",
    "ground_truth",
]
PROVENANCE_COLUMNS = ["input_image_path", "image_sha256", "image_sha256_source"]


def model_columns(tag: str) -> list:
    return [
        f"model_{tag}_id",
        f"model_{tag}_revision",
        f"model_{tag}_source_json",
        f"model_{tag}_generated_answer",
        f"model_{tag}_normalized_prediction",
        f"model_{tag}_normalized_ground_truth",
        f"model_{tag}_is_correct",
        *[f"model_{tag}_{m}" for m in METRICS],
        f"model_{tag}_extra_metrics_source",
    ]


OUTPUT_COLUMNS = (
    IDENTITY_COLUMNS + ALL_PARAMS + PROVENANCE_COLUMNS + model_columns("3b") + model_columns("7b")
)


class PairingError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Rebuild in memory and require the existing outputs to be identical; write nothing.",
    )
    return parser.parse_args()


def same(a, b) -> bool:
    """Type-strict equality (so 1 != 1.0 and True != 1)."""
    return type(a) is type(b) and a == b


def read_text(path: Path) -> str:
    if not path.is_file():
        raise PairingError(f"Required source file is missing: {path}")
    with open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def read_csv_rows(path: Path) -> list:
    return list(csv.DictReader(io.StringIO(read_text(path))))


def read_json(path: Path) -> dict:
    return json.loads(read_text(path))


def git(*args: str) -> str:
    try:
        proc = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8")
    except FileNotFoundError as exc:
        raise PairingError("git is required to verify that inputs are committed.") from exc
    if proc.returncode != 0:
        raise PairingError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def committed_blob_ids(inputs: list) -> dict:
    """Require every input to be tracked and unmodified; return {path: blob id}."""
    listed = {}
    for line in git("ls-files", "-s", "--", "results", "data/pilot", "scripts").splitlines():
        meta, path = line.split("\t", 1)
        listed[path] = meta.split()[1]
    modified = set(git("diff", "--name-only", "HEAD", "--", "results", "data/pilot", "scripts").splitlines())
    blob_ids = {}
    for path in inputs:
        key = path.as_posix()
        if key not in listed:
            raise PairingError(f"Input is not tracked by git: {key}")
        if key in modified:
            raise PairingError(f"Input differs from HEAD: {key}")
        blob_ids[key] = listed[key]
    return blob_ids


# --------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------

def condition_key(family: str, severity: str, image_id: str, question_id: str) -> str:
    return f"{family}/{severity}/{image_id}/{question_id}"


def load_checksum_file(path: Path) -> dict:
    records = {}
    for line in read_text(path).splitlines():
        if not line.strip():
            continue
        digest, rel_path = line.split(maxsplit=1)
        rel_path = rel_path.lstrip("*").strip()
        if rel_path in records:
            raise PairingError(f"{path}: duplicate checksum entry for {rel_path}")
        records[rel_path] = digest
    return records


def build_plan() -> list:
    """Return the 260 conditions in production order with frozen metadata."""
    jpeg_rows = read_csv_rows(JPEG_MANIFEST)
    clean_sha = {}
    for row in jpeg_rows:
        previous = clean_sha.setdefault(row["image_id"], row["source_sha256"])
        if previous != row["source_sha256"]:
            raise PairingError(f"{JPEG_MANIFEST}: inconsistent source_sha256 for image_id={row['image_id']}")

    plan = []
    clean_ids = []
    for row in read_csv_rows(CLEAN_ORDER_CSV):
        image_id, question_id = row["image_id"], row["question_id"]
        if image_id not in clean_sha:
            raise PairingError(f"No committed clean-image hash for image_id={image_id}")
        clean_ids.append((image_id, question_id))
        plan.append({
            "family": "clean",
            "severity": "clean",
            "corruption": None,
            "image_id": image_id,
            "question_id": question_id,
            "question": row["question"],
            "ground_truth": row["ground_truth"],
            "params": {},
            "input_image_path": None,
            "image_sha256": clean_sha[image_id],
            "image_sha256_source": f"{JPEG_MANIFEST.as_posix()}:source_sha256",
        })
    if len(clean_ids) != CONDITIONS_PER_CELL or len(set(clean_ids)) != CONDITIONS_PER_CELL:
        raise PairingError(f"{CLEAN_ORDER_CSV}: expected {CONDITIONS_PER_CELL} unique clean conditions.")
    if set(clean_sha) != {image_id for image_id, _ in clean_ids}:
        raise PairingError("jpeg manifest source_sha256 does not cover exactly the clean image_ids.")
    clean_text = {(p["image_id"], p["question_id"]): p for p in plan}

    for spec in FAMILIES:
        checksums = load_checksum_file(spec["checksum_file"]) if spec["checksum_file"] else None
        rows = read_csv_rows(spec["manifest"])
        for row in rows:
            ids = (row["image_id"], row["question_id"])
            if ids not in clean_text:
                raise PairingError(f"{spec['manifest']}: {ids} is not a clean condition.")
            for field in ("question", "ground_truth"):
                if row[field] != clean_text[ids][field]:
                    raise PairingError(f"{spec['manifest']}: {field} differs from clean for {ids}.")
            if row["severity"] not in SEVERITIES:
                raise PairingError(f"{spec['manifest']}: unknown severity {row['severity']!r}.")
            image_path = row[spec["path_column"]]
            if checksums is None:
                digest, source = row["output_sha256"], f"{JPEG_MANIFEST.as_posix()}:output_sha256"
            else:
                if image_path not in checksums:
                    raise PairingError(f"{spec['checksum_file']}: no checksum for {image_path}")
                digest, source = checksums[image_path], spec["checksum_file"].as_posix()
            plan.append({
                "family": spec["family"],
                "severity": row["severity"],
                "corruption": spec["corruption"],
                "image_id": row["image_id"],
                "question_id": row["question_id"],
                "question": row["question"],
                "ground_truth": row["ground_truth"],
                "params": {name: cast(row[name]) for name, cast in spec["params"]},
                "input_image_path": image_path,
                "image_sha256": digest,
                "image_sha256_source": source,
            })

    for index, cond in enumerate(plan):
        for part in ("image_id", "question_id"):
            if not cond[part].isdigit():
                raise PairingError(f"Non-numeric {part} {cond[part]!r}; key could collide.")
        cond["condition_index"] = index
        cond["condition_key"] = condition_key(cond["family"], cond["severity"], cond["image_id"], cond["question_id"])

    keys = [c["condition_key"] for c in plan]
    if len(keys) != EXPECTED_TOTAL or len(set(keys)) != EXPECTED_TOTAL:
        raise PairingError(f"Plan has {len(keys)} keys ({len(set(keys))} unique); expected {EXPECTED_TOTAL}.")
    cells = Counter((c["family"], c["severity"]) for c in plan)
    expected_cells = {("clean", "clean"): CONDITIONS_PER_CELL}
    expected_cells.update({(s["family"], sev): CONDITIONS_PER_CELL for s in FAMILIES for sev in SEVERITIES})
    if dict(cells) != expected_cells:
        raise PairingError(f"Plan family/severity counts {dict(cells)} != expected {expected_cells}.")
    return plan


# --------------------------------------------------------------------------
# Per-model records
# --------------------------------------------------------------------------

def result_path(tag: str, cond: dict) -> Path:
    root = MODELS[tag]["root"]
    name = f"{cond['image_id']}_{cond['question_id']}.json"
    if cond["family"] == "clean":
        return root / "clean_pilot" / name
    return root / f"{cond['family']}_pilot" / cond["severity"] / name


def expected_result_files(tag: str) -> set:
    root = REPO_ROOT / MODELS[tag]["root"]
    found = set((root / "clean_pilot").glob("*.json"))
    for spec in FAMILIES:
        found |= set((root / f"{spec['family']}_pilot").glob("*/*.json"))
    return {p.relative_to(REPO_ROOT).as_posix() for p in found}


def check_identity(tag: str, cond: dict, data: dict, path: Path, counter: Counter) -> None:
    def require(field, actual, expected):
        if not same(actual, expected):
            counter[f"{tag}:{field}"] += 1
            raise PairingError(f"{path}: {field} = {actual!r}, expected {expected!r}.")

    for field in ("image_id", "question_id", "question", "ground_truth"):
        require(field, data.get(field), cond[field])
    require("model_id", data.get("model_id"), MODELS[tag]["model_id"])
    require("model_revision", data.get("model_revision"), MODELS[tag]["revision"])

    if cond["family"] == "clean":
        present = [f for f in ("corruption", "severity", "image_path", *ALL_PARAMS) if f in data]
        if present:
            raise PairingError(f"{path}: clean result carries corruption fields {present}.")
    else:
        require("corruption", data.get("corruption"), cond["corruption"])
        require("severity", data.get("severity"), cond["severity"])
        require("image_path", data.get("image_path"), cond["input_image_path"])
        for name, value in cond["params"].items():
            require(name, data.get(name), value)
        foreign = [f for f in ALL_PARAMS if f in data and f not in cond["params"]]
        if foreign:
            raise PairingError(f"{path}: parameters of another family present: {foreign}.")

    if tag == "7b":
        require("condition_index", data.get("condition_index"), cond["condition_index"])
        require("condition_key", data.get("condition_key"),
                f"{cond['family']}/{cond['severity']}/{cond['image_id']}_{cond['question_id']}")
        require("condition_type", data.get("condition_type"), "clean" if cond["family"] == "clean" else "corrupted")
        require("corruption_family", data.get("corruption_family"), cond["family"])
        require("condition_severity", data.get("condition_severity"), cond["severity"])
        stored_params = data.get("corruption_parameters")
        if not isinstance(stored_params, dict) or list(stored_params) != list(cond["params"]) or                 any(not same(stored_params[k], v) for k, v in cond["params"].items()):
            counter[f"{tag}:corruption_parameters"] += 1
            raise PairingError(f"{path}: corruption_parameters = {stored_params!r}, expected {cond['params']!r}.")
        require("image_sha256", data.get("image_sha256"), cond["image_sha256"])
        require("slurm_job_id", data.get("run_provenance", {}).get("slurm_job_id"), PRODUCTION_JOB_ID)
        if cond["family"] != "clean":
            require("input_image_path", data.get("input_image_path"), cond["input_image_path"])


def check_metric(value, reference, label: str, stats: Counter) -> None:
    if isinstance(reference, int) and not isinstance(reference, bool):
        if not same(value, reference):
            raise PairingError(f"{label}: {value!r} != recomputed {reference!r}.")
        stats["exact"] += 1
        return
    if not isinstance(value, float) or not math.isfinite(value):
        raise PairingError(f"{label}: {value!r} is not a finite float.")
    if value == reference:
        stats["exact"] += 1
    elif math.isclose(value, reference, rel_tol=0.0, abs_tol=VALIDATION_ABS_TOLERANCE):
        stats["within_tolerance"] += 1
    else:
        raise PairingError(
            f"{label}: authoritative {value!r} differs from recomputed {reference!r} "
            f"by more than {VALIDATION_ABS_TOLERANCE}."
        )


def check_ranges(values: dict, label: str) -> None:
    for m in ("mean_generated_token_probability", "min_generated_token_probability"):
        if not 0.0 <= values[m] <= 1.0:
            raise PairingError(f"{label}: {m}={values[m]!r} outside [0, 1].")
    for m in ("mean_predictive_entropy", "max_predictive_entropy", "mean_token_nll"):
        if values[m] < 0.0:
            raise PairingError(f"{label}: {m}={values[m]!r} is negative.")
    if values["num_non_special_answer_tokens"] < 1:
        raise PairingError(f"{label}: no non-special answer tokens.")


def model_fields(tag: str, cond: dict, clean_metrics: dict, state: dict) -> dict:
    path = result_path(tag, cond)
    data = read_json(REPO_ROOT / path)
    check_identity(tag, cond, data, path, state["identity_mismatches"])

    # Authoritative values: stored JSON, except 3B clean extras from the clean-analysis CSV.
    values = {m: data[m] for m in ALWAYS_STORED_METRICS}
    if tag == "3b" and cond["family"] == "clean":
        for m in ("max_predictive_entropy", "mean_token_nll"):
            if m in data:
                raise PairingError(f"{path}: unexpected stored {m} in 3B clean JSON.")
        row = clean_metrics.get((cond["image_id"], cond["question_id"]))
        if row is None:
            raise PairingError(f"{CLEAN_METRICS_CSV}: no row for {cond['condition_key']}.")
        for field in ("question", "ground_truth", "generated_answer"):
            if row[field] != data[field]:
                raise PairingError(f"{CLEAN_METRICS_CSV}: {field} differs from {path}.")
        for m in ALWAYS_STORED_METRICS:
            parsed = int(row[m]) if m == "num_non_special_answer_tokens" else float(row[m])
            check_metric(parsed, values[m], f"{CLEAN_METRICS_CSV}:{cond['condition_key']}:{m}",
                         state["clean_csv_vs_json"])
        values["max_predictive_entropy"] = float(row["max_predictive_entropy"])
        values["mean_token_nll"] = float(row["mean_token_nll"])
        extra_source = CLEAN_METRICS_CSV.as_posix()
    else:
        for m in ("max_predictive_entropy", "mean_token_nll"):
            if m not in data:
                raise PairingError(f"{path}: stored metric {m} is missing.")
            values[m] = data[m]
        extra_source = "result_json"

    # Validation-only recomputation from per_step (never written to the output).
    recomputed = derive_metrics_for_sample(data, path)
    for m in METRICS:
        check_metric(values[m], recomputed[m], f"{path}:{m}", state["recompute"][(tag, m)])
    check_ranges(values, str(path))

    per_step = data["per_step"]
    if [s["token_id"] for s in per_step] != data["generated_token_ids"]:
        raise PairingError(f"{path}: per_step token ids differ from generated_token_ids.")
    if data["num_generated_steps"] != len(per_step):
        raise PairingError(f"{path}: num_generated_steps inconsistent with per_step.")

    answer = data["generated_answer"]
    if not isinstance(answer, str):
        raise PairingError(f"{path}: generated_answer is not a string.")
    if "\r" in answer or "\n" in answer:
        state["answers_with_newlines"].append(cond["condition_key"])
    normalized_prediction = normalize_answer(answer)
    normalized_ground_truth = normalize_answer(cond["ground_truth"])
    is_correct = normalized_prediction == normalized_ground_truth
    if tag == "7b":
        for field, expected in (
            ("normalized_generated_answer", normalized_prediction),
            ("normalized_ground_truth", normalized_ground_truth),
            ("is_correct", is_correct),
        ):
            if not same(data.get(field), expected):
                raise PairingError(f"{path}: stored {field}={data.get(field)!r} != frozen rule {expected!r}.")
        state["correctness_7b_validated"] += 1
    else:
        if "is_correct" in data:
            raise PairingError(f"{path}: unexpected stored is_correct in a 3B result.")
        state["correctness_3b_derived"] += 1

    fields = {
        f"model_{tag}_id": data["model_id"],
        f"model_{tag}_revision": data["model_revision"],
        f"model_{tag}_source_json": path.as_posix(),
        f"model_{tag}_generated_answer": answer,
        f"model_{tag}_normalized_prediction": normalized_prediction,
        f"model_{tag}_normalized_ground_truth": normalized_ground_truth,
        f"model_{tag}_is_correct": is_correct,
    }
    for m in METRICS:
        fields[f"model_{tag}_{m}"] = values[m]
    fields[f"model_{tag}_extra_metrics_source"] = extra_source
    return fields


# --------------------------------------------------------------------------
# Cross-checks against already committed derived tables (read-only)
# --------------------------------------------------------------------------

def cross_check_analysis_b(rows_by_key: dict, state: dict) -> None:
    """3B values must equal the committed Analysis B trajectory_long tables."""
    for spec in FAMILIES:
        for row in read_csv_rows(spec["analysis_long"]):
            stage = row["stage"]
            family = "clean" if stage == "clean" else spec["family"]
            key = condition_key(family, stage, row["image_id"], row["question_id"])
            if key not in rows_by_key:
                raise PairingError(f"{spec['analysis_long']}: unknown condition {key}.")
            paired = rows_by_key[key]
            for col, paired_col in (
                ("generated_answer", "model_3b_generated_answer"),
                ("normalized_generated_answer", "model_3b_normalized_prediction"),
                ("normalized_ground_truth", "model_3b_normalized_ground_truth"),
            ):
                if row[col] != paired[paired_col]:
                    raise PairingError(f"{spec['analysis_long']}: {col} differs for {key}.")
            if parse_bool_str(row["is_correct"]) != paired["model_3b_is_correct"]:
                raise PairingError(f"{spec['analysis_long']}: is_correct differs for {key}.")
            for m in METRICS:
                parsed = int(row[m]) if m == "num_non_special_answer_tokens" else float(row[m])
                if not same(parsed, paired[f"model_3b_{m}"]):
                    raise PairingError(f"{spec['analysis_long']}: {m} differs for {key}.")
            state["analysis_b_rows_checked"] += 1


def cross_check_7b_summary(plan: list, rows_by_key: dict, state: dict) -> None:
    """7B values must equal the committed production summary, row for row."""
    rows = read_csv_rows(SUMMARY_7B_CSV)
    if len(rows) != len(plan):
        raise PairingError(f"{SUMMARY_7B_CSV}: {len(rows)} rows, expected {len(plan)}.")
    for cond, row in zip(plan, rows):
        paired = rows_by_key[cond["condition_key"]]
        if int(row["condition_index"]) != cond["condition_index"] or \
                row["corruption_family"] != cond["family"] or row["severity"] != cond["severity"] or \
                row["image_id"] != cond["image_id"] or row["question_id"] != cond["question_id"]:
            raise PairingError(f"{SUMMARY_7B_CSV}: row {row['condition_index']} is out of production order.")
        if row["image_sha256"] != paired["image_sha256"]:
            raise PairingError(f"{SUMMARY_7B_CSV}: image_sha256 differs for {cond['condition_key']}.")
        for col, paired_col in (
            ("generated_answer", "model_7b_generated_answer"),
            ("normalized_generated_answer", "model_7b_normalized_prediction"),
            ("normalized_ground_truth", "model_7b_normalized_ground_truth"),
        ):
            if row[col] != paired[paired_col]:
                raise PairingError(f"{SUMMARY_7B_CSV}: {col} differs for {cond['condition_key']}.")
        if parse_bool_str(row["is_correct"]) != paired["model_7b_is_correct"]:
            raise PairingError(f"{SUMMARY_7B_CSV}: is_correct differs for {cond['condition_key']}.")
        for m in METRICS:
            parsed = int(row[m]) if m == "num_non_special_answer_tokens" else float(row[m])
            if not same(parsed, paired[f"model_7b_{m}"]):
                raise PairingError(f"{SUMMARY_7B_CSV}: {m} differs for {cond['condition_key']}.")
        state["summary_7b_rows_checked"] += 1


# --------------------------------------------------------------------------
# Build, serialize, validate
# --------------------------------------------------------------------------

def build_rows(plan: list, state: dict) -> list:
    clean_metrics = {}
    for row in read_csv_rows(CLEAN_METRICS_CSV):
        key = (row["image_id"], row["question_id"])
        if key in clean_metrics:
            raise PairingError(f"{CLEAN_METRICS_CSV}: duplicate row for {key}.")
        clean_metrics[key] = row
    clean_keys = {(c["image_id"], c["question_id"]) for c in plan if c["family"] == "clean"}
    if set(clean_metrics) != clean_keys:
        raise PairingError(f"{CLEAN_METRICS_CSV}: rows do not match the 20 clean conditions.")

    for tag in MODELS:
        expected = {result_path(tag, c).as_posix() for c in plan}
        found = expected_result_files(tag)
        if found != expected:
            raise PairingError(
                f"{tag} result files differ from the plan: missing {sorted(expected - found)[:5]}, "
                f"unexpected {sorted(found - expected)[:5]}."
            )

    rows = []
    for cond in plan:
        row = {
            "condition_index": cond["condition_index"],
            "condition_key": cond["condition_key"],
            "family": cond["family"],
            "severity": cond["severity"],
            "corruption": cond["corruption"],
            "image_id": cond["image_id"],
            "question_id": cond["question_id"],
            "question": cond["question"],
            "ground_truth": cond["ground_truth"],
        }
        for name in ALL_PARAMS:
            row[name] = cond["params"].get(name)
        row["input_image_path"] = cond["input_image_path"]
        row["image_sha256"] = cond["image_sha256"]
        row["image_sha256_source"] = cond["image_sha256_source"]
        for tag in MODELS:
            row.update(model_fields(tag, cond, clean_metrics, state))
        if row["model_3b_normalized_ground_truth"] != row["model_7b_normalized_ground_truth"]:
            raise PairingError(f"{cond['condition_key']}: normalized ground truth differs between models.")
        if list(row) != OUTPUT_COLUMNS:
            raise PairingError("Internal error: output column order drifted.")
        rows.append(row)
    return rows


def csv_cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    return str(value)


def render_csv(rows: list) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(OUTPUT_COLUMNS)
    for row in rows:
        writer.writerow([csv_cell(row[c]) for c in OUTPUT_COLUMNS])
    return buffer.getvalue()


def render_jsonl(rows: list) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)


def validate_rendered(rows: list, csv_text: str, jsonl_text: str, state: dict) -> None:
    """Parse the serialized outputs back and require an exact match with the rows."""
    parsed_csv = list(csv.reader(io.StringIO(csv_text)))
    if parsed_csv[0] != OUTPUT_COLUMNS or len(parsed_csv) != len(rows) + 1:
        raise PairingError("CSV header or row count mismatch after serialization.")
    for row, cells in zip(rows, parsed_csv[1:]):
        if cells != [csv_cell(row[c]) for c in OUTPUT_COLUMNS]:
            raise PairingError(f"CSV round-trip mismatch for {row['condition_key']}.")
        for m in METRICS:
            for tag in MODELS:
                col = OUTPUT_COLUMNS.index(f"model_{tag}_{m}")
                value = int(cells[col]) if m == "num_non_special_answer_tokens" else float(cells[col])
                if not same(value, row[f"model_{tag}_{m}"]):
                    raise PairingError(f"CSV numeric round-trip mismatch: {row['condition_key']} {tag} {m}.")
    parsed_jsonl = [json.loads(line) for line in jsonl_text.splitlines()]
    if len(parsed_jsonl) != len(rows):
        raise PairingError("JSONL row count mismatch.")
    for row, record in zip(rows, parsed_jsonl):
        if list(record) != OUTPUT_COLUMNS or any(not same(record[c], row[c]) for c in OUTPUT_COLUMNS):
            raise PairingError(f"JSONL round-trip mismatch for {row['condition_key']}.")
    csv_keys = [cells[1] for cells in parsed_csv[1:]]
    jsonl_keys = [record["condition_key"] for record in parsed_jsonl]
    if csv_keys != jsonl_keys:
        raise PairingError("CSV and JSONL condition keys/order differ.")
    state["round_trip_rows"] = len(rows)


def final_checks(plan: list, rows: list) -> dict:
    keys = [r["condition_key"] for r in rows]
    if len(rows) != EXPECTED_TOTAL or len(set(keys)) != EXPECTED_TOTAL:
        raise PairingError(f"{len(rows)} rows / {len(set(keys))} unique keys; expected {EXPECTED_TOTAL}.")
    if keys != [c["condition_key"] for c in plan]:
        raise PairingError("Row order differs from the production plan.")
    if [r["condition_index"] for r in rows] != list(range(EXPECTED_TOTAL)):
        raise PairingError("condition_index is not 0..259 in row order.")
    for row in rows:
        for tag in MODELS:
            for m in FLOAT_METRICS:
                if not math.isfinite(row[f"model_{tag}_{m}"]):
                    raise PairingError(f"{row['condition_key']}: non-finite {tag} {m}.")
    return {
        "cells": Counter((r["family"], r["severity"]) for r in rows),
        "first_key": keys[0],
        "last_key": keys[-1],
    }


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render_report(plan: list, summary: dict, state: dict, blob_ids: dict, csv_text: str, jsonl_text: str) -> str:
    json_inputs = sorted(k for k in blob_ids if k.endswith(".json"))
    other_inputs = sorted(k for k in blob_ids if not k.endswith(".json"))
    json_digest = sha256_text("".join(f"{blob_ids[k]} {k}\n" for k in json_inputs))

    lines = [
        "# 3B <-> 7B paired dataset: pairing validation",
        "",
        "Generated by `scripts/build_3b_7b_paired_dataset.py`. Data construction and",
        "validation record only; it contains no model comparison or interpretation.",
        "",
        "## Outputs",
        "",
        "| File | Rows | SHA-256 (LF bytes) |",
        "|---|---|---|",
        f"| `{(OUTPUT_DIR / CSV_NAME).as_posix()}` | {len(plan)} | `{sha256_text(csv_text)}` |",
        f"| `{(OUTPUT_DIR / JSONL_NAME).as_posix()}` | {len(plan)} | `{sha256_text(jsonl_text)}` |",
        "",
        "## Models",
        "",
        "| Tag | Model | Revision | Results |",
        "|---|---|---|---|",
    ]
    for tag, spec in MODELS.items():
        lines.append(f"| {tag} | `{spec['model_id']}` | `{spec['revision']}` | `{spec['root'].as_posix()}/` |")
    lines += [
        "",
        f"7B results are the production run of Slurm job {PRODUCTION_JOB_ID} (checked in every 7B JSON).",
        "",
        "## Canonical key and order",
        "",
        "- Key: `(family, severity, image_id, question_id)`, string form",
        "  `family/severity/image_id/question_id`; clean is `clean/clean/...`.",
        "  image_id/question_id are digit-only, so the string form is collision-free.",
        "- Families: `clean`, `blur`, `dark`, `noise`, `jpeg`; the original corruption string",
        "  (`gaussian_blur`, `brightness_reduction`, `gaussian_noise`, `jpeg_recompression`) is kept",
        "  in `corruption` (empty for clean).",
        f"- Order: clean in `{CLEAN_ORDER_CSV.as_posix()}` row order, then blur, dark, noise, jpeg,",
        "  each in committed manifest row order. Equal to the 7B `condition_index` order",
        "  (checked per JSON and against `summary_all_conditions.csv`).",
        f"- First key: `{summary['first_key']}`; last key: `{summary['last_key']}`.",
        "",
        "## Condition counts",
        "",
        "| Family | clean | mild | medium | severe | total |",
        "|---|---|---|---|---|---|",
    ]
    cells = summary["cells"]
    for family in ["clean"] + [s["family"] for s in FAMILIES]:
        counts = [cells.get((family, sev), 0) for sev in ["clean"] + SEVERITIES]
        lines.append(f"| {family} | " + " | ".join(str(c) for c in counts) + f" | {sum(counts)} |")
    lines.append(f"| **total** | | | | | **{sum(cells.values())}** |")

    lines += [
        "",
        "## Metric sources",
        "",
        "Authoritative values are copied verbatim; recomputation is used only for validation.",
        "",
        "| Metric | 3B clean (20) | 3B corrupted (240) | 7B (260) |",
        "|---|---|---|---|",
    ]
    for m in METRICS:
        clean_src = f"`{CLEAN_METRICS_CSV.as_posix()}`" if m in ("max_predictive_entropy", "mean_token_nll") \
            else "stored result JSON"
        lines.append(f"| `{m}` | {clean_src} | stored result JSON | stored result JSON |")
    lines += [
        "",
        f"- The 20 3B clean `max_predictive_entropy` and `mean_token_nll` values come from `{CLEAN_METRICS_CSV.as_posix()}`",
        "  (the 3B clean JSONs do not store them; the builder fails if they ever do).",
        "- No locally recomputed value is written to the outputs.",
        "- `model_<tag>_extra_metrics_source` records, per row, where max entropy / NLL came from.",
        "",
        "## Validation recomputation",
        "",
        "Every authoritative metric is compared with a recomputation from `per_step` by",
        "`scripts/derive_clean_uncertainty_metrics.py::derive_metrics_for_sample`",
        f"(absolute tolerance {VALIDATION_ABS_TOLERANCE:g}; integers exact). Differences within",
        "tolerance are <=2-ULP float effects of the inference platform (Python 3.12 compensated",
        "`sum()`, libm `log` rounding), found in Checkpoint 10B.",
        "",
        "| Model | Metric | exact | within tolerance | beyond tolerance |",
        "|---|---|---|---|---|",
    ]
    for tag in MODELS:
        for m in METRICS:
            stats = state["recompute"][(tag, m)]
            lines.append(f"| {tag} | `{m}` | {stats['exact']} | {stats['within_tolerance']} | 0 |")
    clean_stats = state["clean_csv_vs_json"]
    lines += [
        "",
        f"3B clean: the four metrics also stored in the JSONs equal `{CLEAN_METRICS_CSV.as_posix()}`"
        f" ({clean_stats['exact']} exact, {clean_stats['within_tolerance']} within tolerance, 0 beyond).",
        "",
        "## Frozen metadata and input images",
        "",
        "Checked type-strictly for both models against the committed plan: image_id, question_id,",
        "question, ground_truth, corruption, severity, image_path, every corruption parameter,",
        "model id/revision; for 7B also condition_index/key/type, corruption_family,",
        "condition_severity, corruption_parameters, input_image_path, image_sha256, Slurm job id.",
        "",
        f"- Frozen-metadata mismatches: {sum(state['identity_mismatches'].values())}",
        f"- Image-hash mismatches (7B `image_sha256` vs committed 3B-era records): 0 of {len(plan)}",
        "  - blur/dark/noise: `data/pilot/checksums/<family>_png_sha256.txt`",
        f"  - jpeg: `{JPEG_MANIFEST.as_posix()}` `output_sha256`",
        f"  - clean: `{JPEG_MANIFEST.as_posix()}` `source_sha256` (3B clean JSONs record no",
        "    image path or hash; `input_image_path` is left empty for clean)",
        "",
        "## Correctness",
        "",
        "Frozen rule `normalize_answer` (`scripts/analyze_blur_trajectories.py`): lowercase, strip,",
        "delete `string.punctuation`, collapse whitespace, exact equality.",
        "",
        f"- 3B: derived at build time for {state['correctness_3b_derived']} conditions (no stored correctness).",
        f"- 7B: stored `normalized_generated_answer`, `normalized_ground_truth`, `is_correct` reproduce the rule for"
        f" {state['correctness_7b_validated']} of {len(plan)} conditions; 0 mismatches.",
        "- Normalized ground truth is identical for 3B and 7B in every row.",
        "",
        "## Cross-checks with committed derived tables",
        "",
        f"- Analysis B `results/<family>_analysis/trajectory_long.csv`: {state['analysis_b_rows_checked']} rows"
        " (80 per family, clean rows repeated per family); 3B answers, normalized fields, is_correct and all"
        " six metrics identical.",
        f"- `{SUMMARY_7B_CSV.as_posix()}`: {state['summary_7b_rows_checked']} rows; order, image hash, answers,"
        " normalized fields, is_correct and all six metrics identical.",
        f"- CSV and JSONL re-parsed: {state['round_trip_rows']} rows, identical keys, order and values.",
        "- Non-finite (NaN/Inf) metric values: 0.",
        f"- Generated answers containing line breaks: {len(state['answers_with_newlines'])}.",
        "",
        "## Inputs",
        "",
        "All inputs are tracked by git and unmodified relative to HEAD at build time.",
        "",
        f"- {len(json_inputs)} result JSONs; SHA-256 over sorted `<git blob id> <path>` lines: `{json_digest}`",
        "",
        "| Input | git blob |",
        "|---|---|",
    ]
    for k in other_inputs:
        lines.append(f"| `{k}` | `{blob_ids[k]}` |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if not Path.cwd().samefile(REPO_ROOT):
        raise PairingError(f"Run from the repository root ({REPO_ROOT}).")

    state = {
        "identity_mismatches": Counter(),
        "recompute": {(tag, m): Counter() for tag in MODELS for m in METRICS},
        "clean_csv_vs_json": Counter(),
        "correctness_3b_derived": 0,
        "correctness_7b_validated": 0,
        "analysis_b_rows_checked": 0,
        "summary_7b_rows_checked": 0,
        "answers_with_newlines": [],
    }

    plan = build_plan()
    rows = build_rows(plan, state)
    rows_by_key = {r["condition_key"]: r for r in rows}
    cross_check_analysis_b(rows_by_key, state)
    cross_check_7b_summary(plan, rows_by_key, state)
    summary = final_checks(plan, rows)

    inputs = [CLEAN_ORDER_CSV, CLEAN_METRICS_CSV, SUMMARY_7B_CSV, JPEG_MANIFEST,
              Path("scripts/analyze_blur_trajectories.py"), Path("scripts/derive_clean_uncertainty_metrics.py")]
    for spec in FAMILIES:
        inputs += [spec["manifest"], spec["analysis_long"]]
        if spec["checksum_file"]:
            inputs.append(spec["checksum_file"])
    inputs += [result_path(tag, c) for tag in MODELS for c in plan]
    blob_ids = committed_blob_ids(sorted(set(inputs)))

    csv_text = render_csv(rows)
    jsonl_text = render_jsonl(rows)
    validate_rendered(rows, csv_text, jsonl_text, state)
    report_text = render_report(plan, summary, state, blob_ids, csv_text, jsonl_text)
    outputs = {CSV_NAME: csv_text, JSONL_NAME: jsonl_text, REPORT_NAME: report_text}

    out_dir = REPO_ROOT / OUTPUT_DIR
    if args.check:
        for name, text in outputs.items():
            existing = read_text(out_dir / name).replace("\r\n", "\n")
            if existing != text:
                raise PairingError(f"{OUTPUT_DIR / name} differs from a fresh build.")
        print(f"CHECK OK: {len(outputs)} outputs in {OUTPUT_DIR.as_posix()} equal a fresh build.")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, text in outputs.items():
            with open(out_dir / name, "w", encoding="utf-8", newline="") as f:
                f.write(text)
            print(f"Wrote {(OUTPUT_DIR / name).as_posix()}")

    cells = summary["cells"]
    print(f"rows={len(rows)} unique_keys={len({r['condition_key'] for r in rows})} "
          f"first={summary['first_key']} last={summary['last_key']}")
    print("cells: " + ", ".join(f"{f}/{s}={n}" for (f, s), n in cells.items()))
    print(f"metadata_mismatches={sum(state['identity_mismatches'].values())} "
          f"analysis_b_rows={state['analysis_b_rows_checked']} summary_7b_rows={state['summary_7b_rows_checked']} "
          f"answers_with_newlines={len(state['answers_with_newlines'])}")


if __name__ == "__main__":
    try:
        main()
    except PairingError as exc:
        print(f"PAIRING FAILED: {exc}", file=sys.stderr)
        sys.exit(1)

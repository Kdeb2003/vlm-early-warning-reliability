"""Independent (Analysis B) Gaussian-noise trajectory analysis.

The corruption is additive zero-mean Gaussian noise with standard deviation
noise_std = 10 / 25 / 50 (pixel-value units). Per image, one standard-normal
base field is drawn from SeedSequence([20260924, int(image_id)]) and reused
for every severity (clean + noise_std * base_noise), followed by
np.clip(..., 0, 255).astype(np.uint8), which truncates fractional values,
and saved as PNG. Its committed source label, used here as corruption_family,
is gaussian_noise.

Only noise_std (the one parameter that varies by severity) is a trajectory
column. noise_mean (constant 0) and noise_seed (a per-image label,
"20260924,<image_id>", identical across severities) are validated in every
source and recorded as protocol provenance in validation_summary.json.

Builds per-sample clean -> mild -> medium -> severe trajectories for the
frozen 20-sample GQA pilot from committed source results only:

    clean:  results/clean_pilot/<image_id>_<question_id>.json   (primary)
            results/clean_analysis/uncertainty_metrics.csv       (full metric set)
    noise:  results/noise_pilot/<severity>/<image_id>_<question_id>.json (primary)
            results/noise_pilot/summary.csv                       (cross-check)
            data/pilot/noise_manifest.csv                         (cross-check)
            scripts/make_noise_test.py                            (protocol check, read as text)

The clean JSON records do not contain max_predictive_entropy or
mean_token_nll; for the clean stage those two values are taken from
results/clean_analysis/uncertainty_metrics.csv. Every other clean value is
taken from the clean JSON and cross-checked against that CSV.

No inference, no GPU, no image generation, and no recomputation of any
uncertainty metric: metric values are copied from the sources, and only
differences between stages (deltas) are computed here.

Answer normalization (frozen): lowercase -> strip leading/trailing
whitespace -> delete string.punctuation -> collapse internal whitespace;
correctness is exact equality of the normalized strings. Answer-change flags
compare normalized generated answers.

Outputs (written only if every validation check passes):

    results/noise_analysis/trajectory_long.csv      80 rows (20 samples x 4 stages)
    results/noise_analysis/trajectory_wide.csv      20 rows (one per sample)
    results/noise_analysis/validation_summary.json  validation evidence

CSV conventions: NA is an empty field; booleans are True/False; floats are
written with Python repr (shortest exact round-trip). Clean rows carry no
noise_std (empty field, never 0: clean is the uncorrupted reference, not a
generated sigma-0 condition), delta_*_from_clean = 0.0 and empty
delta_*_from_previous / answer_changed_from_previous.

Source integrity is checked two ways, because with core.autocrlf=true the
working-tree CSVs may legitimately hold CRLF bytes while their committed
blobs are LF:
  * repository integrity: every input's filter-aware git blob id
    (git hash-object --path) must equal its blob in HEAD;
  * mutation protection: every input's raw working-tree SHA-256 must be
    identical before and after the run.

The tables are first written to temporary files, re-read from disk and
validated a second time (events are re-derived by a separate code path from
the written correctness sequence) before being moved into place. Any failed
check aborts with a non-zero exit and leaves no output tables behind.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import string
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

CLEAN_JSON_DIR = Path("results/clean_pilot")
CLEAN_METRICS_CSV = Path("results/clean_analysis/uncertainty_metrics.csv")
NOISE_RESULTS_DIR = Path("results/noise_pilot")
NOISE_SUMMARY_CSV = NOISE_RESULTS_DIR / "summary.csv"
NOISE_MANIFEST_CSV = Path("data/pilot/noise_manifest.csv")
DEFAULT_OUTPUT_DIR = Path("results/noise_analysis")

NOISE_GENERATOR = Path("scripts/make_noise_test.py")

# Committed git blob ids (source de6bed5, unchanged at 7bd148b) of the two noise CSVs.
EXPECTED_COMMITTED_BLOBS = {
    NOISE_SUMMARY_CSV.as_posix(): "ef5a7deeac5880564dfd2fe366e5ef8ae750d611",
    NOISE_MANIFEST_CSV.as_posix(): "4bbf651dc096b3f5694c1d6b2709b2cac59790fb",
}

CORRUPTION_FAMILY = "gaussian_noise"
STAGES = ["clean", "mild", "medium", "severe"]
STAGE_INDEX = {stage: i for i, stage in enumerate(STAGES)}
CORRUPTED_STAGES = STAGES[1:]

# Compared numerically (float equality), never as text ("10" == "10.0").
EXPECTED_NOISE_STD = {"mild": 10.0, "medium": 25.0, "severe": 50.0}
EXPECTED_NOISE_MEAN = 0.0
MASTER_SEED = 20260924

# Frozen generation protocol, recorded in validation_summary.json (not table columns).
NOISE_PROTOCOL = {
    "corruption_family": CORRUPTION_FAMILY,
    "noise_mean": 0,
    "noise_std": {"mild": 10, "medium": 25, "severe": 50},
    "master_seed": MASTER_SEED,
    "seed_label_format": "20260924,<image_id>",
    "seed_sequence_rule": "SeedSequence([20260924, int(image_id)])",
    "base_noise_reused_across_severities": True,
    "severities_generated_from_clean": True,
    "clipping": [0, 255],
    "conversion": "astype(np.uint8)",
    "fractional_conversion_behavior": "truncation",
    "output_format": "PNG",
}
# Code the committed generator must contain (checked as exact text, not executed).
GENERATOR_REQUIRED_SNIPPETS = {
    "master_seed": "MASTER_SEED = 20260924",
    "noise_std_levels": '"mild": 10,\n    "medium": 25,\n    "severe": 50,',
    "clean_decoded_as_rgb_float32": (
        'clean_img = Image.open(image_path).convert("RGB")\n'
        "    clean_array = np.asarray(clean_img, dtype=np.float32)"
    ),
    "seed_sequence_per_image": "np.random.SeedSequence([MASTER_SEED, int(image_id)])",
    "default_rng": "np.random.default_rng(seed_sequence)",
    "one_standard_normal_base_field": (
        "base_noise = rng.normal(loc=0.0, scale=1.0, size=clean_array.shape)"
    ),
    "severity_loop_after_base_field": "for level, sigma in levels.items():",
    "scaled_from_clean": "noisy = clean_array + sigma * base_noise",
    "clip_and_truncating_uint8": "noisy = np.clip(noisy, 0, 255).astype(np.uint8)",
    "png_output": 'Image.fromarray(noisy).save(out_path, format="PNG")',
}

EXPECTED_SAMPLES = 20
EXPECTED_CORRECT = {"clean": 17, "mild": 17, "medium": 16, "severe": 14}

# Source-derived event targets (Checkpoint 5A inspection of the raw results).
EXPECTED_FAILURE_TRANSITIONS_BY_STAGE = {"mild": 1, "medium": 1, "severe": 2}
EXPECTED_RECOVERY_TRANSITIONS = 1
EXPECTED_FIRST_FAILURE_STAGE_COUNTS = {"clean": 3, "mild": 1, "none": 14, "severe": 2}
EXPECTED_FIRST_CORRUPTION_FAILURE_SEVERITY_COUNTS = {
    "already_incorrect_clean": 3, "mild": 1, "none": 14, "severe": 2,
}
EXPECTED_EVER_FAILED = 4
EXPECTED_EVER_RECOVERED = 0
EXPECTED_FINAL_SEVERE_CORRECT = 14

# image_id: (stage, previous raw answer, current raw answer) of every expected
# correct -> incorrect transition; no other failure transition may exist.
EXPECTED_FAILURES = {
    "2384946": ("mild", "girl", "woman"),
    "2340293": ("medium", "path", "road"),
    "2372563": ("severe", "yes", "no"),
    "2410522": ("severe", "boy", "child"),
}
# Same form for every expected incorrect -> correct transition.
EXPECTED_RECOVERIES = {
    "2340293": ("mild", "sidewalk", "path"),
}
# 2340293 recovers from its clean baseline error at mild, then fails at
# medium: the failure is corruption-stage, but the recovery precedes it.
EXPECTED_SAMPLE_EVENTS = {
    "2340293": {
        "first_failure_stage": "clean",
        "first_corruption_failure_severity": "already_incorrect_clean",
        "ever_failed_under_corruption": True,
        "ever_recovered_after_failure": False,
        "final_severe_correct": False,
    },
}

CONTINUOUS_METRICS = [
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
]
# Metrics present in the clean JSON records (the other two come from the CSV).
CLEAN_JSON_METRICS = CONTINUOUS_METRICS[:3]

DELTA_TOLERANCE = 1e-12

KNOWN_BASELINE_ERRORS = {
    # image_id: (ground_truth, raw clean answer, normalized clean answer)
    "2340293": ("path", "sidewalk", "sidewalk"),
    "2385984": ("vase", "plant", "plant"),
    "713470": ("lake", "Water.", "water"),
}

# Full clean..severe expectations for samples whose raw answers differ in
# case/punctuation only, or change more than once. Per stage:
# (raw answer, normalized answer, answer_changed_from_clean, answer_changed_from_previous)
NORMALIZATION_SPECIAL_CASES = {
    "2342823": [("No", "no", False, None), ("no", "no", False, False),
                ("no", "no", False, False), ("no", "no", False, False)],
    "2352191": [("Restaurant", "restaurant", False, None), ("restaurant", "restaurant", False, False),
                ("restaurant", "restaurant", False, False), ("restaurant", "restaurant", False, False)],
    "2353402": [("train", "train", False, None), ("Train", "train", False, False),
                ("train", "train", False, False), ("train", "train", False, False)],
    "2353910": [("Yes", "yes", False, None), ("yes", "yes", False, False),
                ("yes", "yes", False, False), ("yes", "yes", False, False)],
    "2384946": [("girl", "girl", False, None), ("woman", "woman", True, True),
                ("woman", "woman", True, False), ("Woman", "woman", True, False)],
    "713470": [("Water.", "water", False, None), ("Water", "water", False, False),
               ("Water", "water", False, False), ("Water", "water", False, False)],
    "2340293": [("sidewalk", "sidewalk", False, None), ("path", "path", True, True),
                ("road", "road", True, True), ("beach", "beach", True, True)],
    "2385984": [("plant", "plant", False, None), ("plant", "plant", False, False),
                ("plant", "plant", False, False), ("plant", "plant", False, False)],
}
# Full clean..severe correctness and transition expectations for 2340293.
EXPECTED_SAMPLE_TRAJECTORIES = {
    "2340293": {
        "is_correct": [False, True, False, False],
        "correctness_transition_from_previous": [
            "clean_baseline", "recovery", "failure", "stable_incorrect",
        ],
    },
}

# Source consistency spot-check (not an external target): every stage of this
# sample is compared field by field against a fresh read of its source records.
SPOT_CHECK_IMAGE_ID = "2353402"

CLEAN_METRICS_COLUMNS = [
    "image_id", "question_id", "question", "ground_truth", "generated_answer",
    *CONTINUOUS_METRICS, "num_non_special_answer_tokens",
]
NOISE_SUMMARY_COLUMNS = [
    "image_id", "question_id", "question", "ground_truth", "corruption", "severity",
    "noise_mean", "noise_std", "noise_seed", "generated_answer", *CONTINUOUS_METRICS,
    "num_generated_steps", "num_non_special_answer_tokens",
]
NOISE_MANIFEST_COLUMNS = [
    "image_id", "question_id", "question", "ground_truth", "severity", "noise_mean",
    "noise_std", "noise_seed", "image_path",
]
PROVENANCE_KEYS = [
    "model_id", "model_revision", "dtype", "do_sample", "num_beams",
    "max_new_tokens", "entropy_log_base", "entropy_unit",
]

NOISE_FIELDS = ["noise_std"]
DELTA_FROM_CLEAN = [f"delta_{m}_from_clean" for m in CONTINUOUS_METRICS]
DELTA_FROM_PREVIOUS = [f"delta_{m}_from_previous" for m in CONTINUOUS_METRICS]

LONG_COLUMNS = [
    "image_id", "question_id", "question", "ground_truth",
    "corruption_family", "stage", "stage_index",
    *NOISE_FIELDS,
    "generated_answer", "normalized_generated_answer", "normalized_ground_truth", "is_correct",
    "answer_changed_from_clean", "answer_changed_from_previous",
    "correctness_transition_from_previous",
    *CONTINUOUS_METRICS, "num_non_special_answer_tokens",
    *DELTA_FROM_CLEAN, *DELTA_FROM_PREVIOUS,
    "num_generated_steps", "source_record",
]

# Per-stage block repeated for every stage in the wide table as <stage>_<column>.
WIDE_STAGE_COLUMNS = [
    *NOISE_FIELDS,
    "generated_answer", "normalized_generated_answer", "is_correct",
    "answer_changed_from_clean", "answer_changed_from_previous",
    "correctness_transition_from_previous",
    *CONTINUOUS_METRICS, "num_non_special_answer_tokens",
    *DELTA_FROM_CLEAN, *DELTA_FROM_PREVIOUS,
]
EVENT_COLUMNS = [
    "first_failure_stage",
    "first_corruption_failure_severity",
    "ever_failed_under_corruption",
    "ever_recovered_after_failure",
    "final_severe_correct",
]
WIDE_COLUMNS = [
    "image_id", "question_id", "question", "ground_truth", "normalized_ground_truth",
    "corruption_family",
    *[f"{stage}_{col}" for stage in STAGES for col in WIDE_STAGE_COLUMNS],
    *EVENT_COLUMNS,
]

BOOL_COLUMNS = {
    "is_correct", "answer_changed_from_clean", "answer_changed_from_previous",
    "ever_failed_under_corruption", "ever_recovered_after_failure", "final_severe_correct",
}
INT_COLUMNS = {
    "stage_index", "num_non_special_answer_tokens", "num_generated_steps",
}
FLOAT_COLUMNS = (
    set(CONTINUOUS_METRICS) | set(DELTA_FROM_CLEAN) | set(DELTA_FROM_PREVIOUS) | set(NOISE_FIELDS)
)


class ValidationError(Exception):
    pass


# ---------------------------------------------------------------- helpers

_PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)
_WHITESPACE_RUN = re.compile(r"\s+")


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = text.strip()
    text = text.translate(_PUNCTUATION_TABLE)
    text = _WHITESPACE_RUN.sub(" ", text)
    return text


def transition_label(previous_correct: bool, current_correct: bool) -> str:
    if previous_correct and current_correct:
        return "stable_correct"
    if previous_correct and not current_correct:
        return "failure"
    if not previous_correct and current_correct:
        return "recovery"
    return "stable_incorrect"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_bool_str(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValidationError(f"Expected 'True' or 'False', got {value!r}")


def parse_int_str(value: str) -> int:
    if not re.fullmatch(r"-?[0-9]+", value):
        raise ValidationError(f"Expected an integer string, got {value!r}")
    return int(value)


def parse_float_str(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValidationError(f"Non-finite float value {value!r}")
    return result


def require_int(value, what: str) -> int:
    if type(value) is not int:
        raise ValidationError(f"{what}: expected int, got {type(value).__name__} {value!r}")
    return value


def require_float(value, what: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise ValidationError(f"{what}: expected finite float, got {value!r}")
    return value


def require_str(value, what: str) -> str:
    if type(value) is not str:
        raise ValidationError(f"{what}: expected str, got {type(value).__name__} {value!r}")
    return value


def format_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def base_column(column: str) -> str:
    """Strip a wide-table <stage>_ prefix from a per-stage column name."""
    for stage in STAGES:
        prefix = f"{stage}_"
        if column.startswith(prefix) and column[len(prefix):] in WIDE_STAGE_COLUMNS:
            return column[len(prefix):]
    return column


def parse_output_value(column: str, value: str):
    if value == "":
        return None
    column = base_column(column)
    if column in BOOL_COLUMNS:
        return parse_bool_str(value)
    if column in FLOAT_COLUMNS:
        return parse_float_str(value)
    if column in INT_COLUMNS:
        return parse_int_str(value)
    return value


def read_csv(path: Path, expected_columns: list) -> list:
    with open(REPO_ROOT / path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected_columns:
            raise ValidationError(
                f"{path}: columns {reader.fieldnames} != expected {expected_columns}"
            )
        return list(reader)


def read_json(path: Path) -> dict:
    with open(REPO_ROOT / path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: Path, columns: list, rows: list) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: format_value(row[col]) for col in columns})


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout


class Checks:
    def __init__(self):
        self.results = []

    def expect(self, name: str, observed, expected) -> None:
        self.results.append({
            "check": name,
            "expected": expected,
            "observed": observed,
            "passed": observed == expected,
        })

    def failed(self) -> list:
        return [r for r in self.results if not r["passed"]]


# ---------------------------------------------------------------- source integrity

def input_files() -> list:
    paths = [CLEAN_METRICS_CSV, NOISE_SUMMARY_CSV, NOISE_MANIFEST_CSV, NOISE_GENERATOR]
    paths += sorted(p.relative_to(REPO_ROOT) for p in (REPO_ROOT / CLEAN_JSON_DIR).glob("*.json"))
    for stage in CORRUPTED_STAGES:
        paths += sorted(
            p.relative_to(REPO_ROOT) for p in (REPO_ROOT / NOISE_RESULTS_DIR / stage).glob("*.json")
        )
    return [p.as_posix() for p in paths]


def git_integrity(paths: list, checks: Checks) -> dict:
    """Filter-aware comparison of every input with its committed blob in HEAD."""
    committed = {}
    for line in git("ls-tree", "-r", "HEAD", "--", *paths).splitlines():
        meta, path = line.split("\t", 1)
        committed[path] = meta.split()[2]
    worktree = {}
    for path in paths:
        worktree[path] = git("hash-object", f"--path={path}", "--", path).strip()
    untracked = sorted(set(paths) - set(committed))
    mismatched = sorted(p for p in paths if p in committed and worktree[p] != committed[p])
    diff_clean = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", *paths], cwd=REPO_ROOT
    ).returncode == 0

    checks.expect("git_untracked_inputs", untracked, [])
    checks.expect("git_filtered_blob_mismatches_vs_head", mismatched, [])
    checks.expect("git_diff_head_quiet_for_inputs", diff_clean, True)
    for path, blob in EXPECTED_COMMITTED_BLOBS.items():
        checks.expect(f"committed_blob_id:{path}", committed.get(path), blob)
        checks.expect(f"worktree_filtered_blob_id:{path}", worktree.get(path), blob)
    return {
        "method": "git ls-tree HEAD (committed blob) vs git hash-object --path (filter-aware worktree blob)",
        "files_checked": len(paths),
        "untracked_inputs": untracked,
        "mismatched_inputs": mismatched,
        "git_diff_head_quiet": diff_clean,
        "noise_csv_blob_ids": {
            path: {"committed": committed.get(path), "worktree_filtered": worktree.get(path)}
            for path in EXPECTED_COMMITTED_BLOBS
        },
    }


# ---------------------------------------------------------------- source loading

def load_json_records(directory: Path, stage: str, checks: Checks) -> dict:
    paths = sorted((REPO_ROOT / directory).glob("*.json"))
    checks.expect(f"{stage}_json_file_count", len(paths), EXPECTED_SAMPLES)
    records = {}
    for full_path in paths:
        path = full_path.relative_to(REPO_ROOT)
        record = read_json(path)
        image_id = require_str(record["image_id"], f"{path} image_id")
        question_id = require_str(record["question_id"], f"{path} question_id")
        if full_path.name != f"{image_id}_{question_id}.json":
            raise ValidationError(f"{path}: filename does not match {image_id}_{question_id}")
        key = (image_id, question_id)
        if key in records:
            raise ValidationError(f"Duplicate {stage} JSON record for {key}")
        record["_source_record"] = path.as_posix()
        records[key] = record
    return records


def load_clean(checks: Checks) -> tuple:
    json_records = load_json_records(CLEAN_JSON_DIR, "clean", checks)
    csv_rows = read_csv(CLEAN_METRICS_CSV, CLEAN_METRICS_COLUMNS)
    checks.expect("clean_metrics_csv_row_count", len(csv_rows), EXPECTED_SAMPLES)

    csv_by_key = {}
    for row in csv_rows:
        key = (row["image_id"], row["question_id"])
        if key in csv_by_key:
            raise ValidationError(f"Duplicate clean metrics CSV row for {key}")
        csv_by_key[key] = row
    checks.expect(
        "clean_json_vs_csv_key_set_equal", set(json_records) == set(csv_by_key), True
    )

    mismatches = Counter()
    stages = {}
    for key, record in json_records.items():
        row = csv_by_key[key]
        what = record["_source_record"]
        for field in ("question", "ground_truth", "generated_answer"):
            if require_str(record[field], f"{what} {field}") != row[field]:
                mismatches[field] += 1
        for metric in CLEAN_JSON_METRICS:
            if require_float(record[metric], f"{what} {metric}") != parse_float_str(row[metric]):
                mismatches[metric] += 1
        num_tokens = require_int(record["num_non_special_answer_tokens"], what)
        if num_tokens != parse_int_str(row["num_non_special_answer_tokens"]):
            mismatches["num_non_special_answer_tokens"] += 1

        stages[key] = {
            "question": record["question"],
            "ground_truth": record["ground_truth"],
            "generated_answer": record["generated_answer"],
            **{m: record[m] for m in CLEAN_JSON_METRICS},
            "max_predictive_entropy": parse_float_str(row["max_predictive_entropy"]),
            "mean_token_nll": parse_float_str(row["mean_token_nll"]),
            "num_non_special_answer_tokens": num_tokens,
            "num_generated_steps": require_int(record["num_generated_steps"], what),
            "noise": None,
            "source_record": record["_source_record"],
            "provenance": tuple(record[k] for k in PROVENANCE_KEYS),
        }
    checks.expect("clean_shared_field_mismatches", sum(mismatches.values()), 0)
    return stages, dict(mismatches)


def load_noise(checks: Checks) -> tuple:
    records = {}
    for stage in CORRUPTED_STAGES:
        for key, record in load_json_records(NOISE_RESULTS_DIR / stage, stage, checks).items():
            if record["severity"] != stage:
                raise ValidationError(
                    f"{record['_source_record']}: severity {record['severity']!r} in {stage}/"
                )
            records[key + (stage,)] = record

    summary_rows = read_csv(NOISE_SUMMARY_CSV, NOISE_SUMMARY_COLUMNS)
    manifest_rows = read_csv(NOISE_MANIFEST_CSV, NOISE_MANIFEST_COLUMNS)
    checks.expect("noise_summary_row_count", len(summary_rows), 3 * EXPECTED_SAMPLES)
    checks.expect("noise_manifest_row_count", len(manifest_rows), 3 * EXPECTED_SAMPLES)

    def index(rows, name):
        indexed = {}
        for row in rows:
            key = (row["image_id"], row["question_id"], row["severity"])
            if key in indexed:
                raise ValidationError(f"Duplicate {name} row for {key}")
            indexed[key] = row
        return indexed

    summary = index(summary_rows, "summary.csv")
    manifest = index(manifest_rows, "noise_manifest.csv")
    checks.expect("noise_summary_vs_json_key_set_equal", set(summary) == set(records), True)
    checks.expect("noise_manifest_vs_json_key_set_equal", set(manifest) == set(records), True)

    summary_mismatches = Counter()
    manifest_mismatches = Counter()
    noise_std_mismatches = 0
    noise_mean_mismatches = 0
    noise_seed_mismatches = 0
    corruption_label_mismatches = 0
    image_path_problems = 0
    seeds_by_sample = {}
    stages = {}
    for key, record in records.items():
        image_id, _, stage = key
        what = record["_source_record"]
        noise_std = require_float(record["noise_std"], f"{what} noise_std")
        noise_mean = require_float(record["noise_mean"], f"{what} noise_mean")
        noise_seed = require_str(record["noise_seed"], f"{what} noise_seed")
        metrics = {m: require_float(record[m], f"{what} {m}") for m in CONTINUOUS_METRICS}
        num_tokens = require_int(record["num_non_special_answer_tokens"], what)
        num_steps = require_int(record["num_generated_steps"], what)
        image_path = require_str(record["image_path"], f"{what} image_path")

        # summary.csv vs JSON
        s = summary[key]
        for field in ("question", "ground_truth", "corruption", "severity", "generated_answer",
                      "noise_seed"):
            if require_str(record[field], f"{what} {field}") != s[field]:
                summary_mismatches[field] += 1
        if noise_std != parse_float_str(s["noise_std"]):
            summary_mismatches["noise_std"] += 1
        if noise_mean != parse_float_str(s["noise_mean"]):
            summary_mismatches["noise_mean"] += 1
        for metric in CONTINUOUS_METRICS:
            if metrics[metric] != parse_float_str(s[metric]):
                summary_mismatches[metric] += 1
        if num_tokens != parse_int_str(s["num_non_special_answer_tokens"]):
            summary_mismatches["num_non_special_answer_tokens"] += 1
        if num_steps != parse_int_str(s["num_generated_steps"]):
            summary_mismatches["num_generated_steps"] += 1

        # manifest vs JSON
        m = manifest[key]
        for field in ("question", "ground_truth", "severity", "noise_seed"):
            if record[field] != m[field]:
                manifest_mismatches[field] += 1
        if noise_std != parse_float_str(m["noise_std"]):
            manifest_mismatches["noise_std"] += 1
        if noise_mean != parse_float_str(m["noise_mean"]):
            manifest_mismatches["noise_mean"] += 1
        if image_path != m["image_path"]:
            manifest_mismatches["image_path"] += 1

        # Frozen Gaussian-noise protocol, checked numerically / exactly in all three sources.
        for source_noise_std in (noise_std, parse_float_str(s["noise_std"]),
                                 parse_float_str(m["noise_std"])):
            if source_noise_std != EXPECTED_NOISE_STD[stage]:
                noise_std_mismatches += 1
        for source_noise_mean in (noise_mean, parse_float_str(s["noise_mean"]),
                                  parse_float_str(m["noise_mean"])):
            if source_noise_mean != EXPECTED_NOISE_MEAN:
                noise_mean_mismatches += 1
        for source_noise_seed in (noise_seed, s["noise_seed"], m["noise_seed"]):
            if source_noise_seed != f"{MASTER_SEED},{image_id}":
                noise_seed_mismatches += 1
        seeds_by_sample.setdefault(key[:2], set()).update(
            (noise_seed, s["noise_seed"], m["noise_seed"])
        )
        for label in (record["corruption"], s["corruption"]):
            if label != CORRUPTION_FAMILY:
                corruption_label_mismatches += 1
        if image_path != f"data/pilot/corruptions/noise/{stage}/{image_id}.png":
            image_path_problems += 1

        stages[key] = {
            "question": record["question"],
            "ground_truth": record["ground_truth"],
            "generated_answer": record["generated_answer"],
            **metrics,
            "num_non_special_answer_tokens": num_tokens,
            "num_generated_steps": num_steps,
            "noise": {"noise_std": noise_std},
            "source_record": what,
            "provenance": tuple(record[k] for k in PROVENANCE_KEYS),
        }

    checks.expect("noise_summary_vs_json_mismatches", sum(summary_mismatches.values()), 0)
    checks.expect("noise_manifest_vs_json_mismatches", sum(manifest_mismatches.values()), 0)
    checks.expect("noise_std_mismatches", noise_std_mismatches, 0)
    checks.expect("noise_mean_mismatches", noise_mean_mismatches, 0)
    checks.expect("noise_seed_label_mismatches", noise_seed_mismatches, 0)
    checks.expect(
        "noise_seed_differs_across_severities",
        sorted(f"{k[0]}_{k[1]}" for k, seeds in seeds_by_sample.items() if len(seeds) != 1), [],
    )
    checks.expect("noise_corruption_label_mismatches", corruption_label_mismatches, 0)
    checks.expect("noise_image_path_not_expected_png", image_path_problems, 0)
    return stages, dict(summary_mismatches), dict(manifest_mismatches)


def check_generator_protocol(checks: Checks) -> dict:
    """Confirm the committed generator's source text implements the frozen protocol."""
    source = (REPO_ROOT / NOISE_GENERATOR).read_text(encoding="utf-8").replace("\r\n", "\n")
    present = {name: snippet in source for name, snippet in GENERATOR_REQUIRED_SNIPPETS.items()}
    # Ordering: base field drawn once per image, before (outside) the severity loop,
    # and every severity is scaled from clean_array.
    order_ok = (
        source.index(GENERATOR_REQUIRED_SNIPPETS["seed_sequence_per_image"])
        < source.index(GENERATOR_REQUIRED_SNIPPETS["one_standard_normal_base_field"])
        < source.index(GENERATOR_REQUIRED_SNIPPETS["severity_loop_after_base_field"])
        < source.index(GENERATOR_REQUIRED_SNIPPETS["scaled_from_clean"])
        < source.index(GENERATOR_REQUIRED_SNIPPETS["clip_and_truncating_uint8"])
    ) if all(present.values()) else False
    checks.expect("generator_missing_protocol_snippets",
                  sorted(k for k, v in present.items() if not v), [])
    checks.expect("generator_protocol_order", order_ok, True)
    # Exactly one draw and one clean array: no redraw per severity and no chaining
    # (neither clean_array nor base_noise may be reassigned inside the loop).
    checks.expect("generator_rng_normal_calls", source.count("rng.normal("), 1)
    checks.expect("generator_assignments_to_base_noise", source.count("base_noise = "), 1)
    checks.expect("generator_assignments_to_clean_array", source.count("clean_array = "), 1)
    checks.expect("generator_assignments_to_noisy", source.count("noisy = "), 2)
    return {
        "file": NOISE_GENERATOR.as_posix(),
        "method": "exact source-text snippets and their order (generator not executed)",
        "snippets_present": present,
        "order_seed_base_loop_scale_clip": order_ok,
    }


# ---------------------------------------------------------------- table building

def build_long_rows(clean: dict, noise: dict) -> list:
    rows = []
    for image_id, question_id in sorted(clean):
        trajectory = [clean[(image_id, question_id)]] + [
            noise[(image_id, question_id, stage)] for stage in CORRUPTED_STAGES
        ]
        normalized_gt = normalize_answer(trajectory[0]["ground_truth"])
        previous = None
        for stage, source in zip(STAGES, trajectory):
            normalized = normalize_answer(source["generated_answer"])
            is_correct = normalized == normalized_gt
            row = {
                "image_id": image_id,
                "question_id": question_id,
                "question": source["question"],
                "ground_truth": source["ground_truth"],
                "corruption_family": CORRUPTION_FAMILY,
                "stage": stage,
                "stage_index": STAGE_INDEX[stage],
                **{f: (source["noise"][f] if source["noise"] else None) for f in NOISE_FIELDS},
                "generated_answer": source["generated_answer"],
                "normalized_generated_answer": normalized,
                "normalized_ground_truth": normalized_gt,
                "is_correct": is_correct,
                **{m: source[m] for m in CONTINUOUS_METRICS},
                "num_non_special_answer_tokens": source["num_non_special_answer_tokens"],
                "num_generated_steps": source["num_generated_steps"],
                "source_record": source["source_record"],
            }
            if previous is None:
                clean_row = row
                row["answer_changed_from_clean"] = False
                row["answer_changed_from_previous"] = None
                row["correctness_transition_from_previous"] = "clean_baseline"
                for m in CONTINUOUS_METRICS:
                    row[f"delta_{m}_from_clean"] = 0.0
                    row[f"delta_{m}_from_previous"] = None
            else:
                row["answer_changed_from_clean"] = (
                    normalized != clean_row["normalized_generated_answer"]
                )
                row["answer_changed_from_previous"] = (
                    normalized != previous["normalized_generated_answer"]
                )
                row["correctness_transition_from_previous"] = transition_label(
                    previous["is_correct"], is_correct
                )
                for m in CONTINUOUS_METRICS:
                    row[f"delta_{m}_from_clean"] = row[m] - clean_row[m]
                    row[f"delta_{m}_from_previous"] = row[m] - previous[m]
            rows.append(row)
            previous = row
    return rows


def trajectory_events(stage_rows: list) -> dict:
    """Events from the transition labels of one ordered (clean..severe) trajectory."""
    first_failure_stage = next(
        (r["stage"] for r in stage_rows if not r["is_correct"]), "none"
    )
    if not stage_rows[0]["is_correct"]:
        first_corruption_failure_severity = "already_incorrect_clean"
    else:
        first_corruption_failure_severity = first_failure_stage

    ever_failed = False
    ever_recovered = False
    for r in stage_rows[1:]:
        label = r["correctness_transition_from_previous"]
        if label == "failure":
            ever_failed = True
        elif label == "recovery" and ever_failed:
            ever_recovered = True
    return {
        "first_failure_stage": first_failure_stage,
        "first_corruption_failure_severity": first_corruption_failure_severity,
        "ever_failed_under_corruption": ever_failed,
        "ever_recovered_after_failure": ever_recovered,
        "final_severe_correct": stage_rows[-1]["is_correct"],
    }


def build_wide_rows(long_rows: list) -> list:
    by_sample = {}
    for row in long_rows:
        by_sample.setdefault((row["image_id"], row["question_id"]), []).append(row)
    wide = []
    for key in sorted(by_sample):
        stage_rows = sorted(by_sample[key], key=lambda r: r["stage_index"])
        first = stage_rows[0]
        out = {
            "image_id": first["image_id"],
            "question_id": first["question_id"],
            "question": first["question"],
            "ground_truth": first["ground_truth"],
            "normalized_ground_truth": first["normalized_ground_truth"],
            "corruption_family": first["corruption_family"],
        }
        for r in stage_rows:
            for col in WIDE_STAGE_COLUMNS:
                out[f"{r['stage']}_{col}"] = r[col]
        out.update(trajectory_events(stage_rows))
        wide.append(out)
    return wide


# ---------------------------------------------------------------- validation of written tables

def read_output_csv(path: Path, expected_columns: list) -> list:
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected_columns:
            raise ValidationError(f"{path}: unexpected columns {reader.fieldnames}")
        return [{c: parse_output_value(c, row[c]) for c in expected_columns} for row in reader]


def spot_check_against_sources(stages: dict) -> list:
    """Compare one sample's written rows with a fresh read of its source records."""
    problems = []
    clean_row = stages["clean"]
    image_id, question_id = clean_row["image_id"], clean_row["question_id"]
    clean_json = read_json(CLEAN_JSON_DIR / f"{image_id}_{question_id}.json")
    clean_csv = next(
        r for r in read_csv(CLEAN_METRICS_CSV, CLEAN_METRICS_COLUMNS)
        if (r["image_id"], r["question_id"]) == (image_id, question_id)
    )
    expected = {
        "clean": {
            "question": clean_json["question"],
            "ground_truth": clean_json["ground_truth"],
            "generated_answer": clean_json["generated_answer"],
            "noise_std": None,
            **{m: clean_json[m] for m in CLEAN_JSON_METRICS},
            "max_predictive_entropy": float(clean_csv["max_predictive_entropy"]),
            "mean_token_nll": float(clean_csv["mean_token_nll"]),
            "num_non_special_answer_tokens": clean_json["num_non_special_answer_tokens"],
            "num_generated_steps": clean_json["num_generated_steps"],
        }
    }
    for stage in CORRUPTED_STAGES:
        record = read_json(NOISE_RESULTS_DIR / stage / f"{image_id}_{question_id}.json")
        expected[stage] = {
            "question": record["question"],
            "ground_truth": record["ground_truth"],
            "generated_answer": record["generated_answer"],
            "noise_std": record["noise_std"],
            **{m: record[m] for m in CONTINUOUS_METRICS},
            "num_non_special_answer_tokens": record["num_non_special_answer_tokens"],
            "num_generated_steps": record["num_generated_steps"],
        }
    for stage, fields in expected.items():
        for field, value in fields.items():
            if stages[stage][field] != value:
                problems.append(f"{stage}.{field}")
    return problems


def validate_outputs(long_path: Path, wide_path: Path, clean: dict, noise: dict,
                     checks: Checks) -> dict:
    long_rows = read_output_csv(long_path, LONG_COLUMNS)
    wide_rows = read_output_csv(wide_path, WIDE_COLUMNS)

    # ---- structure
    checks.expect("long_row_count", len(long_rows), 4 * EXPECTED_SAMPLES)
    checks.expect("wide_row_count", len(wide_rows), EXPECTED_SAMPLES)
    keys = [(r["image_id"], r["question_id"], r["stage"]) for r in long_rows]
    key_set = set(keys)
    samples = sorted({k[:2] for k in keys})
    checks.expect("unique_samples", len(samples), EXPECTED_SAMPLES)
    checks.expect("duplicate_trajectory_keys", len(keys) - len(key_set), 0)
    missing = [s + (st,) for s in samples for st in STAGES if s + (st,) not in key_set]
    checks.expect("missing_stage_combinations", len(missing), 0)
    checks.expect("clean_vs_noise_sample_key_mismatches",
                  len(set(clean) ^ {k[:2] for k in noise}), 0)
    stage_counts = Counter(r["stage"] for r in long_rows)
    checks.expect("stage_counts", {s: stage_counts[s] for s in STAGES},
                  {s: EXPECTED_SAMPLES for s in STAGES})
    checks.expect("unexpected_stage_labels", sorted(set(stage_counts) - set(STAGES)), [])
    checks.expect(
        "stage_index_mismatches",
        sum(r["stage_index"] != STAGE_INDEX[r["stage"]] for r in long_rows), 0,
    )
    sort_key = lambda r: (r["image_id"], r["question_id"], r["stage_index"])
    checks.expect("long_table_sorted", long_rows == sorted(long_rows, key=sort_key), True)
    checks.expect(
        "corruption_family_mismatches",
        sum(r["corruption_family"] != CORRUPTION_FAMILY for r in long_rows), 0,
    )
    checks.expect(
        "question_id_leading_zeros_preserved",
        sorted(q for _, q in samples if q.startswith("0")),
        sorted(q for _, q in clean if q.startswith("0")),
    )

    by_sample = {}
    for r in long_rows:
        by_sample.setdefault((r["image_id"], r["question_id"]), {})[r["stage"]] = r

    # ---- identity consistency across stages
    question_mismatches = sum(
        len({r["question"] for r in stages.values()}) - 1 for stages in by_sample.values()
    )
    gt_mismatches = sum(
        len({r["ground_truth"] for r in stages.values()}) - 1 for stages in by_sample.values()
    )
    checks.expect("question_mismatches_across_stages", question_mismatches, 0)
    checks.expect("ground_truth_mismatches_across_stages", gt_mismatches, 0)

    # ---- values copied faithfully from the sources
    source_value_mismatches = 0
    for r in long_rows:
        key = (r["image_id"], r["question_id"])
        src = clean[key] if r["stage"] == "clean" else noise[key + (r["stage"],)]
        for field in ("question", "ground_truth", "generated_answer", "source_record",
                      "num_non_special_answer_tokens", "num_generated_steps", *CONTINUOUS_METRICS):
            if r[field] != src[field]:
                source_value_mismatches += 1
        for f in NOISE_FIELDS:
            if r[f] != (src["noise"][f] if src["noise"] else None):
                source_value_mismatches += 1
    checks.expect("output_vs_source_value_mismatches", source_value_mismatches, 0)
    provenance = {src["provenance"] for src in list(clean.values()) + list(noise.values())}
    checks.expect("distinct_model_provenance_tuples", len(provenance), 1)

    # ---- noise_std: empty on clean rows (never 1.0), frozen float on corrupted rows
    checks.expect(
        "clean_rows_with_noise_std",
        sum(r["noise_std"] is not None for r in long_rows if r["stage"] == "clean"), 0,
    )
    checks.expect(
        "written_noise_std_mismatches",
        sum(r["noise_std"] != EXPECTED_NOISE_STD[r["stage"]]
            for r in long_rows if r["stage"] != "clean"), 0,
    )

    # ---- finite metrics
    non_finite = sum(
        r[m] is None or not math.isfinite(r[m]) for r in long_rows for m in CONTINUOUS_METRICS
    )
    checks.expect("nan_or_inf_in_continuous_metrics", non_finite, 0)

    # ---- normalization and correctness re-derived from the raw text columns
    normalization_mismatches = 0
    whitespace_edge_cases = 0
    for r in long_rows:
        pred = normalize_answer(r["generated_answer"])
        gt = normalize_answer(r["ground_truth"])
        if pred != r["normalized_generated_answer"] or gt != r["normalized_ground_truth"]:
            normalization_mismatches += 1
        if r["is_correct"] is not (pred == gt):
            normalization_mismatches += 1
        for value in (pred, gt):
            if value != value.strip() or value == "":
                whitespace_edge_cases += 1
    checks.expect("normalization_or_correctness_mismatches", normalization_mismatches, 0)
    # Edge cases where strip-before-punctuation-deletion could leave outer spaces.
    checks.expect("normalized_values_with_outer_whitespace_or_empty", whitespace_edge_cases, 0)

    correct_counts = {
        s: {
            "correct": sum(r["is_correct"] for r in long_rows if r["stage"] == s),
            "incorrect": sum(not r["is_correct"] for r in long_rows if r["stage"] == s),
        }
        for s in STAGES
    }
    checks.expect(
        "correctness_counts", correct_counts,
        {s: {"correct": c, "incorrect": EXPECTED_SAMPLES - c} for s, c in EXPECTED_CORRECT.items()},
    )

    # ---- transitions, answer-change flags and deltas re-derived per sample
    transition_mismatches = 0
    answer_change_mismatches = 0
    delta_failures = 0
    delta_exact = 0
    delta_na_expected = 0
    delta_checked = 0
    max_delta_abs_error = 0.0
    for stages in by_sample.values():
        seq = [stages[s] for s in STAGES]
        for i, r in enumerate(seq):
            if i == 0:
                expected_label = "clean_baseline"
                expected_changed_clean, expected_changed_prev = False, None
            else:
                p = seq[i - 1]
                expected_label = {
                    (True, True): "stable_correct",
                    (True, False): "failure",
                    (False, True): "recovery",
                    (False, False): "stable_incorrect",
                }[(p["is_correct"], r["is_correct"])]
                expected_changed_clean = (
                    r["normalized_generated_answer"] != seq[0]["normalized_generated_answer"]
                )
                expected_changed_prev = (
                    r["normalized_generated_answer"] != p["normalized_generated_answer"]
                )
            if r["correctness_transition_from_previous"] != expected_label:
                transition_mismatches += 1
            if (r["answer_changed_from_clean"] is not expected_changed_clean
                    or r["answer_changed_from_previous"] is not expected_changed_prev):
                answer_change_mismatches += 1

            for m in CONTINUOUS_METRICS:
                for kind, ref in (("clean", seq[0]), ("previous", seq[i - 1] if i else None)):
                    written = r[f"delta_{m}_from_{kind}"]
                    delta_checked += 1
                    if i == 0:
                        expected = 0.0 if kind == "clean" else None
                        if expected is None:
                            delta_na_expected += 1
                        if written != expected or (expected is None) != (written is None):
                            delta_failures += 1
                        else:
                            delta_exact += 1
                        continue
                    if written is None:
                        delta_failures += 1
                        continue
                    error = abs(written - (r[m] - ref[m]))
                    max_delta_abs_error = max(max_delta_abs_error, error)
                    if error > DELTA_TOLERANCE:
                        delta_failures += 1
                    elif error == 0.0:
                        delta_exact += 1
    checks.expect("transition_label_mismatches", transition_mismatches, 0)
    checks.expect("answer_change_flag_mismatches", answer_change_mismatches, 0)
    checks.expect("delta_positions_checked", delta_checked, 4 * EXPECTED_SAMPLES * 10)
    checks.expect("delta_validation_failures", delta_failures, 0)

    # ---- events: re-derived from the written correctness sequence only
    event_mismatches = 0
    recovery_erased_first_failure = 0
    wide_vs_long_mismatches = 0
    wide_keys = [(w["image_id"], w["question_id"]) for w in wide_rows]
    checks.expect("wide_duplicate_sample_keys", len(wide_keys) - len(set(wide_keys)), 0)
    checks.expect("wide_sample_set_matches_long", sorted(wide_keys) == samples, True)
    checks.expect("wide_table_sorted", wide_keys == sorted(wide_keys), True)
    for w in wide_rows:
        stages = by_sample[(w["image_id"], w["question_id"])]
        for field in ("question", "ground_truth", "normalized_ground_truth", "corruption_family"):
            if w[field] != stages["clean"][field]:
                wide_vs_long_mismatches += 1
        for s in STAGES:
            for col in WIDE_STAGE_COLUMNS:
                if w[f"{s}_{col}"] != stages[s][col]:
                    wide_vs_long_mismatches += 1

        correct = [stages[s]["is_correct"] for s in STAGES]
        incorrect_positions = [i for i, c in enumerate(correct) if not c]
        expected_first = STAGES[incorrect_positions[0]] if incorrect_positions else "none"
        expected_severity = "already_incorrect_clean" if not correct[0] else expected_first
        failures_at = [i for i in (1, 2, 3) if correct[i - 1] and not correct[i]]
        recoveries_at = [i for i in (1, 2, 3) if not correct[i - 1] and correct[i]]
        expected_events = {
            "first_failure_stage": expected_first,
            "first_corruption_failure_severity": expected_severity,
            "ever_failed_under_corruption": len(failures_at) > 0,
            "ever_recovered_after_failure": any(r > f for f in failures_at for r in recoveries_at),
            "final_severe_correct": correct[3],
        }
        for col, expected in expected_events.items():
            if w[col] != expected:
                event_mismatches += 1
        if expected_events["ever_recovered_after_failure"] and w["first_failure_stage"] == "none":
            recovery_erased_first_failure += 1
    checks.expect("wide_vs_long_value_mismatches", wide_vs_long_mismatches, 0)
    checks.expect("event_mismatches", event_mismatches, 0)
    checks.expect("recovery_erased_first_failure", recovery_erased_first_failure, 0)

    # ---- source-derived event targets
    corrupted = [r for r in long_rows if r["stage"] != "clean"]
    failure_rows = [r for r in corrupted if r["correctness_transition_from_previous"] == "failure"]
    recovery_rows = [r for r in corrupted if r["correctness_transition_from_previous"] == "recovery"]
    failures_by_stage = {
        s: sum(r["stage"] == s for r in failure_rows) for s in CORRUPTED_STAGES
    }
    first_failure_counts = dict(sorted(Counter(w["first_failure_stage"] for w in wide_rows).items()))
    first_severity_counts = dict(sorted(Counter(
        w["first_corruption_failure_severity"] for w in wide_rows).items()))
    ever_failed = sum(w["ever_failed_under_corruption"] for w in wide_rows)
    ever_recovered = sum(w["ever_recovered_after_failure"] for w in wide_rows)
    final_severe = sum(w["final_severe_correct"] for w in wide_rows)
    checks.expect("failure_transitions_by_stage", failures_by_stage,
                  EXPECTED_FAILURE_TRANSITIONS_BY_STAGE)
    checks.expect("recovery_transitions", len(recovery_rows), EXPECTED_RECOVERY_TRANSITIONS)
    checks.expect("first_failure_stage_counts", first_failure_counts,
                  EXPECTED_FIRST_FAILURE_STAGE_COUNTS)
    checks.expect("first_corruption_failure_severity_counts", first_severity_counts,
                  EXPECTED_FIRST_CORRUPTION_FAILURE_SEVERITY_COUNTS)
    checks.expect("ever_failed_under_corruption_count", ever_failed, EXPECTED_EVER_FAILED)
    checks.expect("ever_recovered_after_failure_count", ever_recovered, EXPECTED_EVER_RECOVERED)
    checks.expect("final_severe_correct_count", final_severe, EXPECTED_FINAL_SEVERE_CORRECT)

    # ---- the exact expected failure and recovery transitions, and no others
    def describe(rows):
        return {
            r["image_id"]: [
                r["stage"],
                by_sample[(r["image_id"], r["question_id"])][STAGES[r["stage_index"] - 1]]["generated_answer"],
                r["generated_answer"],
            ]
            for r in rows
        }

    checks.expect("failure_transitions_observed_count", len(failure_rows), len(EXPECTED_FAILURES))
    checks.expect(
        "failure_transitions_exact",
        dict(sorted(describe(failure_rows).items())),
        {k: list(v) for k, v in sorted(EXPECTED_FAILURES.items())},
    )
    checks.expect("recovery_transitions_observed_count", len(recovery_rows), len(EXPECTED_RECOVERIES))
    checks.expect(
        "recovery_transitions_exact",
        dict(sorted(describe(recovery_rows).items())),
        {k: list(v) for k, v in sorted(EXPECTED_RECOVERIES.items())},
    )

    # ---- per-sample event expectations (2340293: recovery before failure)
    sample_event_problems = []
    for image_id, expected_events in EXPECTED_SAMPLE_EVENTS.items():
        matches = [w for w in wide_rows if w["image_id"] == image_id]
        if len(matches) != 1:
            sample_event_problems.append(f"{image_id}:missing")
            continue
        for col, expected in expected_events.items():
            if matches[0][col] != expected:
                sample_event_problems.append(f"{image_id}:{col}={matches[0][col]!r}")
    checks.expect("sample_event_expectation_problems", sample_event_problems, [])

    # ---- per-sample stage-by-stage correctness / transition expectations
    sample_trajectory_problems = []
    for image_id, expected_fields in EXPECTED_SAMPLE_TRAJECTORIES.items():
        matches = [s for s in samples if s[0] == image_id]
        if len(matches) != 1:
            sample_trajectory_problems.append(f"{image_id}:missing")
            continue
        stages = by_sample[matches[0]]
        for col, expected in expected_fields.items():
            observed = [stages[s][col] for s in STAGES]
            if observed != expected:
                sample_trajectory_problems.append(f"{image_id}:{col}={observed!r}")
    checks.expect("sample_trajectory_expectation_problems", sample_trajectory_problems, [])

    # ---- known clean baseline errors
    baseline_problems = 0
    for image_id, (gt, raw, normalized) in KNOWN_BASELINE_ERRORS.items():
        matches = [s for s in samples if s[0] == image_id]
        if len(matches) != 1:
            baseline_problems += 1
            continue
        c = by_sample[matches[0]]["clean"]
        w = next(w for w in wide_rows if (w["image_id"], w["question_id"]) == matches[0])
        if (c["ground_truth"], c["generated_answer"], c["normalized_generated_answer"],
                c["is_correct"]) != (gt, raw, normalized, False):
            baseline_problems += 1
        if (w["first_failure_stage"], w["first_corruption_failure_severity"]) != (
                "clean", "already_incorrect_clean"):
            baseline_problems += 1
    clean_incorrect_ids = sorted(k[0] for k, st in by_sample.items() if not st["clean"]["is_correct"])
    checks.expect("clean_incorrect_image_ids", clean_incorrect_ids, sorted(KNOWN_BASELINE_ERRORS))
    checks.expect("known_baseline_error_problems", baseline_problems, 0)

    # ---- normalization / answer-change special cases
    special_case_problems = []
    for image_id, expected_stages in NORMALIZATION_SPECIAL_CASES.items():
        matches = [s for s in samples if s[0] == image_id]
        if len(matches) != 1:
            special_case_problems.append(f"{image_id}:missing")
            continue
        stages = by_sample[matches[0]]
        for stage, (raw, normalized, changed_clean, changed_prev) in zip(STAGES, expected_stages):
            r = stages[stage]
            observed = (r["generated_answer"], r["normalized_generated_answer"],
                        r["answer_changed_from_clean"], r["answer_changed_from_previous"])
            if observed != (raw, normalized, changed_clean, changed_prev):
                special_case_problems.append(f"{image_id}:{stage}:{observed}")
    checks.expect("normalization_special_case_problems", special_case_problems, [])

    # ---- source consistency spot-check (not an external target)
    spot_matches = [s for s in samples if s[0] == SPOT_CHECK_IMAGE_ID]
    spot_problems = (
        spot_check_against_sources(by_sample[spot_matches[0]]) if len(spot_matches) == 1
        else ["missing"]
    )
    checks.expect("source_consistency_spot_check_2353402_mismatched_fields", spot_problems, [])

    return {
        "stage_counts": {s: stage_counts[s] for s in STAGES},
        "correctness_counts": correct_counts,
        "transition_counts_by_stage": {
            s: dict(sorted(Counter(
                r["correctness_transition_from_previous"] for r in long_rows if r["stage"] == s
            ).items()))
            for s in STAGES
        },
        "corruption_failure_transitions": len(failure_rows),
        "corruption_failure_transitions_by_stage": failures_by_stage,
        "recovery_transitions": len(recovery_rows),
        "answer_changed_from_clean_count": sum(bool(r["answer_changed_from_clean"]) for r in corrupted),
        "answer_changed_from_previous_count": sum(bool(r["answer_changed_from_previous"]) for r in corrupted),
        "first_failure_stage_counts": first_failure_counts,
        "first_corruption_failure_severity_counts": first_severity_counts,
        "ever_failed_under_corruption_count": ever_failed,
        "ever_recovered_after_failure_count": ever_recovered,
        "final_severe_correct_count": final_severe,
        "delta_validation": {
            "positions_checked": delta_checked,
            "numeric_positions": delta_checked - delta_na_expected,
            "expected_na_positions": delta_na_expected,
            "exact_matches": delta_exact,
            "failures": delta_failures,
            "tolerance": DELTA_TOLERANCE,
            "max_abs_error": max_delta_abs_error,
        },
        "source_consistency_spot_check": {
            "label": "source consistency spot-check (not independent external validation)",
            "image_id": SPOT_CHECK_IMAGE_ID,
            "stages_checked": STAGES,
            "mismatched_fields": spot_problems,
        },
    }


# ---------------------------------------------------------------- main

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory (relative to the repo root) for the analysis outputs "
             "(default: results/noise_analysis).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = REPO_ROOT / args.output_dir
    long_path = output_dir / "trajectory_long.csv"
    wide_path = output_dir / "trajectory_wide.csv"
    summary_path = output_dir / "validation_summary.json"
    long_tmp = long_path.with_name(long_path.name + ".tmp")
    wide_tmp = wide_path.with_name(wide_path.name + ".tmp")

    inputs = input_files()
    raw_sha256_before = {p: sha256_file(REPO_ROOT / p) for p in inputs}
    checks = Checks()
    checks.expect("input_file_count", len(inputs), 4 + 4 * EXPECTED_SAMPLES)

    try:
        git_before = git_integrity(inputs, checks)
        clean, clean_mismatches = load_clean(checks)
        noise, summary_mismatches, manifest_mismatches = load_noise(checks)
        generator_evidence = check_generator_protocol(checks)
        checks.expect(
            "clean_vs_noise_sample_set_equal",
            {k[:2] for k in noise} == set(clean) and len(noise) == 3 * len(clean), True,
        )
        failed = checks.failed()
        if failed:
            raise ValidationError(f"Source validation failed: {json.dumps(failed, indent=2)}")

        long_rows = build_long_rows(clean, noise)
        wide_rows = build_wide_rows(long_rows)
        output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(long_tmp, LONG_COLUMNS, long_rows)
        write_csv(wide_tmp, WIDE_COLUMNS, wide_rows)

        results = validate_outputs(long_tmp, wide_tmp, clean, noise, checks)

        raw_sha256_after = {p: sha256_file(REPO_ROOT / p) for p in inputs}
        changed = sorted(p for p in inputs if raw_sha256_after[p] != raw_sha256_before[p])
        checks.expect("raw_sha256_changed_inputs_during_run", changed, [])
        git_after = git_integrity(inputs, checks)

        failed = checks.failed()
        if failed:
            raise ValidationError(f"Output validation failed: {json.dumps(failed, indent=2)}")
    except Exception:
        for tmp in (long_tmp, wide_tmp):
            if tmp.exists():
                tmp.unlink()
        raise

    os.replace(long_tmp, long_path)
    os.replace(wide_tmp, wide_path)

    summary = {
        "analysis": "independent_analysis_B_noise_trajectories",
        "script": "scripts/analyze_noise_trajectories.py",
        "source_git_head": git("rev-parse", "HEAD").strip(),
        "corruption_family": CORRUPTION_FAMILY,
        "stages": STAGES,
        "trajectory_noise_columns": NOISE_FIELDS,
        "noise_std_by_stage": {"clean": None, **EXPECTED_NOISE_STD},
        "protocol_provenance": {
            "note": "generation protocol evidence; not trajectory-table columns",
            **NOISE_PROTOCOL,
            "validated_in_sources": {
                "noise_mean": "0 in every JSON, summary.csv and manifest row (numeric)",
                "noise_std": "10 / 25 / 50 by severity in every source (numeric)",
                "noise_seed": "exactly '20260924,<image_id>' in every source row, "
                              "identical across the three severities of each sample",
            },
            "generator_source_check": generator_evidence,
        },
        "all_checks_passed": True,
        "check_count": len(checks.results),
        "normalization": [
            "lowercase", "strip leading/trailing whitespace",
            "delete string.punctuation", "collapse internal whitespace runs to one space",
            "exact normalized-string comparison",
        ],
        "outputs": {
            p.relative_to(REPO_ROOT).as_posix(): {"sha256": sha256_file(p)}
            for p in (long_path, wide_path)
        },
        "results": results,
        "source_cross_check_mismatch_fields": {
            "clean_json_vs_clean_metrics_csv": clean_mismatches,
            "noise_summary_vs_json": summary_mismatches,
            "noise_manifest_vs_json": manifest_mismatches,
        },
        "checks": checks.results,
        "source_integrity": {
            "git_repository_integrity": {
                "purpose": "inputs identical to HEAD, independent of checkout line endings",
                "before_run": git_before,
                "after_run": git_after,
            },
            "runtime_mutation_protection": {
                "purpose": "raw working-tree bytes identical before and after this run "
                           "(may legitimately contain CRLF under core.autocrlf=true)",
                "algorithm": "sha256",
                "unchanged": True,
                "raw_sha256": raw_sha256_before,
            },
        },
    }
    with open(summary_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    print(f"All {len(checks.results)} checks passed.")
    print(f"Wrote {long_path.relative_to(REPO_ROOT).as_posix()} ({len(long_rows)} rows)")
    print(f"Wrote {wide_path.relative_to(REPO_ROOT).as_posix()} ({len(wide_rows)} rows)")
    print(f"Wrote {summary_path.relative_to(REPO_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

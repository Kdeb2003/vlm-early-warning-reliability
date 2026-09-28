"""Build the canonical Phase-2A 3B <-> 7B corruption-trajectory dataset.

Reads only the committed canonical paired dataset
results/3b_7b_comparison/paired_conditions.csv and reconstructs, per model,
sample and corruption family, the trajectory clean -> mild -> medium -> severe:

    20 samples x 4 families x 2 models = 160 trajectories
    640 stage rows, 480 adjacent transitions, 2400 metric-transition rows

The clean condition is deliberately reused as the starting point of all four
family trajectories of a model/sample (is_shared_clean_baseline = True).

Representation only: event fields are generated mechanically from the frozen
exact-match correctness; no aggregate event analysis, warning evaluation,
threshold or semantic relabeling is performed.

Event fields (trajectory_summary.csv):
  New explicit fields
    first_failure_stage            earliest incorrect stage (clean..severe) or none
    first_c_to_w_severity          earliest corrupted stage with C->W, or none
    any_corrupted_stage_incorrect  any of mild/medium/severe incorrect
    has_recovery                   any adjacent W->C
    first_recovery_stage           to-stage of the earliest W->C, or none
    number_of_C_to_W_transitions, number_of_W_to_C_transitions
  Analysis-B-compatible fields (existing semantics, unchanged)
    already_incorrect_clean            clean stage incorrect
    first_corruption_failure_severity  "already_incorrect_clean" if clean is
                                       incorrect, else first_failure_stage
    ever_failed_under_corruption       any C->W transition
    ever_recovered_after_failure       a W->C occurring after a C->W

Conventions: deltas are literal (current - reference; transition: to - from),
never sign-flipped. At clean: delta_from_clean = 0.0, delta_from_previous,
answer_changed_from_previous and transition_from_previous are null (empty).

Outputs (results/3b_7b_comparison/trajectories/):
    trajectory_long.csv, trajectory_summary.csv, correctness_transitions.csv,
    metric_transition_deltas.csv, TRAJECTORY_VALIDATION.md

Every hard gate raises TrajectoryError. With --check nothing is written and
the existing outputs must equal a fresh build.

Run from the repository root:
    python scripts/build_3b_7b_trajectories.py [--check]
"""

import argparse
import csv
import hashlib
import io
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from analyze_blur_trajectories import normalize_answer
from build_3b_7b_paired_dataset import OUTPUT_COLUMNS as PAIRED_COLUMNS

REPO_ROOT = Path(__file__).resolve().parent.parent
PAIRED_CSV = Path("results/3b_7b_comparison/paired_conditions.csv")
PAIRING_REPORT = Path("results/3b_7b_comparison/PAIRING_VALIDATION.md")
OUTPUT_DIR = Path("results/3b_7b_comparison/trajectories")

MODELS = ["3b", "7b"]
FAMILIES = ["blur", "dark", "noise", "jpeg"]
STAGES = ["clean", "mild", "medium", "severe"]
SEVERITY_INDEX = {s: i for i, s in enumerate(STAGES)}
EXPECTED = {
    "source_rows": 260, "source_columns": 49, "samples": 20, "trajectories": 160,
    "per_model": 80, "per_model_family": 20, "long": 640, "transitions": 480, "metric_deltas": 2400,
    "model_conditions": 520,
}
PARAMS = {
    "blur": ["blur_radius"],
    "dark": ["brightness_factor"],
    "noise": ["noise_mean", "noise_std", "noise_seed"],
    "jpeg": ["jpeg_quality", "jpeg_subsampling", "jpeg_optimize", "jpeg_progressive"],
}
ALL_PARAMS = [p for f in FAMILIES for p in PARAMS[f]]
METRICS = [
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
]
TRANSITION_TYPES = {(True, True): "C->C", (True, False): "C->W", (False, False): "W->W", (False, True): "W->C"}
ANALYSIS_B_LABELS = {"C->C": "stable_correct", "C->W": "failure", "W->W": "stable_incorrect", "W->C": "recovery"}
FORBIDDEN_COLUMN_TERMS = ["warning", "risk", "threshold", "alarm", "semantic", "auroc", "calibrat", "score"]

ANALYSIS_B = {f: {"long": Path(f"results/{f}_analysis/trajectory_long.csv"),
                  "wide": Path(f"results/{f}_analysis/trajectory_wide.csv")} for f in FAMILIES}
ANALYSIS_B_CORRUPTION = {"blur": "gaussian_blur", "dark": "brightness_reduction",
                         "noise": "gaussian_noise", "jpeg": "jpeg_recompression"}

LONG_COLUMNS = [
    "trajectory_key", "model", "model_id", "model_revision", "image_id", "question_id", "question",
    "ground_truth", "family", "source_condition_key", "source_condition_index", "is_shared_clean_baseline",
    "stage", "severity_index", "corruption", *ALL_PARAMS,
    "generated_answer", "normalized_prediction", "normalized_ground_truth", "is_correct",
    "answer_changed_from_clean", "answer_changed_from_previous", "transition_from_previous",
    "num_non_special_answer_tokens", "answer_length_bucket", "is_5plus_tokens",
    *METRICS,
    *[f"delta_{m}_from_clean" for m in METRICS],
    *[f"delta_{m}_from_previous" for m in METRICS],
]
NEW_EVENT_COLUMNS = [
    "first_failure_stage", "first_c_to_w_severity", "any_corrupted_stage_incorrect", "has_recovery",
    "first_recovery_stage", "number_of_C_to_W_transitions", "number_of_W_to_C_transitions",
]
B_EVENT_COLUMNS = [
    "already_incorrect_clean", "first_corruption_failure_severity", "ever_failed_under_corruption",
    "ever_recovered_after_failure",
]
SUMMARY_COLUMNS = [
    "trajectory_key", "model", "model_id", "model_revision", "image_id", "question_id", "family",
    "correctness_pattern", "clean_correct", "mild_correct", "medium_correct", "severe_correct",
    "final_severe_correct", *NEW_EVENT_COLUMNS, *B_EVENT_COLUMNS,
]
TRANSITION_COLUMNS = [
    "transition_key", "transition_index", "model", "trajectory_key", "family", "image_id", "question_id",
    "from_stage", "to_stage", "from_correct", "to_correct", "transition_type", "analysis_b_transition_label",
    "normalized_prediction_from", "normalized_prediction_to", "answer_changed",
    "tokens_from", "tokens_to", "length_bucket_from", "length_bucket_to", "length_bucket_changed",
    *[f"{m}_{suffix}" for m in METRICS for suffix in ("from", "to")],
    *[f"delta_{m}" for m in METRICS],
]
METRIC_DELTA_COLUMNS = [
    "model", "trajectory_key", "transition_key", "transition_index", "family", "image_id", "question_id",
    "from_stage", "to_stage", "transition_type", "metric", "from_value", "to_value", "delta",
]
BOOL_COLUMNS = {
    "is_shared_clean_baseline", "is_correct", "answer_changed_from_clean", "answer_changed_from_previous",
    "is_5plus_tokens", "clean_correct", "mild_correct", "medium_correct", "severe_correct",
    "final_severe_correct", "any_corrupted_stage_incorrect", "has_recovery", "already_incorrect_clean",
    "ever_failed_under_corruption", "ever_recovered_after_failure", "from_correct", "to_correct",
    "answer_changed", "length_bucket_changed",
}
INT_COLUMNS = {
    "source_condition_index", "severity_index", "num_non_special_answer_tokens", "transition_index",
    "tokens_from", "tokens_to", "number_of_C_to_W_transitions", "number_of_W_to_C_transitions",
}
FLOAT_COLUMNS = (
    set(METRICS)
    | {f"delta_{m}_from_clean" for m in METRICS} | {f"delta_{m}_from_previous" for m in METRICS}
    | {f"{m}_{s}" for m in METRICS for s in ("from", "to")} | {f"delta_{m}" for m in METRICS}
    | {"from_value", "to_value", "delta"}
)


class TrajectoryError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise TrajectoryError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="Rebuild in memory and require the existing outputs to be identical; write nothing.")
    return parser.parse_args()


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------

def git(*args: str) -> str:
    try:
        proc = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8")
    except FileNotFoundError as exc:
        raise TrajectoryError("git is required to verify that inputs are committed.") from exc
    require(proc.returncode == 0, f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def require_committed(paths: list) -> None:
    for path in paths:
        require(bool(git("ls-files", "--", path.as_posix()).strip()), f"{path} is not tracked by git.")
        require(not git("diff", "--name-only", "HEAD", "--", path.as_posix()).strip(), f"{path} differs from HEAD.")


def read_text(path: Path) -> str:
    require((REPO_ROOT / path).is_file(), f"Required input is missing: {path}")
    with open(REPO_ROOT / path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def load_source() -> tuple:
    text = read_text(PAIRED_CSV)
    digest = hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()
    match = re.search(r"`results/3b_7b_comparison/paired_conditions\.csv` \| (\d+) \| `([0-9a-f]{64})`",
                      read_text(PAIRING_REPORT))
    require(match is not None, f"{PAIRING_REPORT}: recorded paired CSV SHA-256 not found.")
    require(match.group(2) == digest, f"{PAIRED_CSV} SHA-256 {digest} != recorded {match.group(2)}.")

    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)  # every cell is a str: IDs keep their leading zeros
    require(reader.fieldnames == PAIRED_COLUMNS, "Paired CSV header differs from the canonical 49 columns.")
    require(len(reader.fieldnames) == EXPECTED["source_columns"], "Paired CSV does not have 49 columns.")
    require(len(rows) == EXPECTED["source_rows"], f"Paired CSV has {len(rows)} rows, expected 260.")
    require(len({r["condition_key"] for r in rows}) == EXPECTED["source_rows"], "Duplicate condition keys.")
    for r in rows:
        require(isinstance(r["image_id"], str) and isinstance(r["question_id"], str), "IDs must be strings.")
        require(r["image_id"].isdigit() and r["question_id"].isdigit(), f"{r['condition_key']}: non-numeric ID.")
        require(r["condition_key"] == f"{r['family']}/{r['severity']}/{r['image_id']}/{r['question_id']}",
                f"{r['condition_key']}: key does not match its fields.")
    return rows, digest


# --------------------------------------------------------------------------
# Stage / event logic
# --------------------------------------------------------------------------

def length_bucket(tokens: int) -> str:
    if tokens == 1:
        return "1"
    if 2 <= tokens <= 4:
        return "2-4"
    return "5+"


def parse_bool(value: str) -> bool:
    require(value in ("True", "False"), f"Expected True/False, got {value!r}.")
    return value == "True"


def parse_metric(value: str) -> float:
    number = float(value)
    require(math.isfinite(number), f"Non-finite metric value {value!r}.")
    require(repr(number) == value, f"Metric {value!r} does not round-trip exactly.")
    return number


def trajectory_events(correct: list) -> dict:
    """Event fields from the ordered clean..severe exact-match correctness."""
    transitions = [TRANSITION_TYPES[(correct[i - 1], correct[i])] for i in (1, 2, 3)]
    c_to_w = [STAGES[i] for i, t in zip((1, 2, 3), transitions) if t == "C->W"]
    w_to_c = [STAGES[i] for i, t in zip((1, 2, 3), transitions) if t == "W->C"]
    first_failure = next((s for s, c in zip(STAGES, correct) if not c), "none")

    failed = recovered_after_failure = False
    for t in transitions:
        if t == "C->W":
            failed = True
        elif t == "W->C" and failed:
            recovered_after_failure = True
    return {
        "first_failure_stage": first_failure,
        "first_c_to_w_severity": c_to_w[0] if c_to_w else "none",
        "any_corrupted_stage_incorrect": not all(correct[1:]),
        "has_recovery": bool(w_to_c),
        "first_recovery_stage": w_to_c[0] if w_to_c else "none",
        "number_of_C_to_W_transitions": len(c_to_w),
        "number_of_W_to_C_transitions": len(w_to_c),
        "already_incorrect_clean": not correct[0],
        "first_corruption_failure_severity": "already_incorrect_clean" if not correct[0] else first_failure,
        "ever_failed_under_corruption": failed,
        "ever_recovered_after_failure": recovered_after_failure,
    }


def events_from_pattern(pattern: str) -> dict:
    """Independent re-derivation from the C/W pattern string (validation only)."""
    ok = [ch == "C" for ch in pattern]
    cw = [i for i in range(1, 4) if pattern[i - 1:i + 1] == "CW"]
    wc = [i for i in range(1, 4) if pattern[i - 1:i + 1] == "WC"]
    first_w = pattern.find("W")
    return {
        "first_failure_stage": STAGES[first_w] if first_w >= 0 else "none",
        "first_c_to_w_severity": STAGES[cw[0]] if cw else "none",
        "any_corrupted_stage_incorrect": "W" in pattern[1:],
        "has_recovery": bool(wc),
        "first_recovery_stage": STAGES[wc[0]] if wc else "none",
        "number_of_C_to_W_transitions": len(cw),
        "number_of_W_to_C_transitions": len(wc),
        "already_incorrect_clean": not ok[0],
        "first_corruption_failure_severity": ("already_incorrect_clean" if not ok[0]
                                              else (STAGES[first_w] if first_w >= 0 else "none")),
        "ever_failed_under_corruption": bool(cw),
        "ever_recovered_after_failure": any(r > f for f in cw for r in wc),
    }


def unit_tests() -> dict:
    """W,C,C,W example plus the full 16-pattern truth table."""
    e = trajectory_events([False, True, True, False])
    expected_new = {"first_failure_stage": "clean", "first_c_to_w_severity": "severe",
                    "any_corrupted_stage_incorrect": True, "has_recovery": True, "first_recovery_stage": "mild"}
    for key, value in expected_new.items():
        require(e[key] == value, f"W,C,C,W unit test: {key} = {e[key]!r}, expected {value!r}.")
    # The same pattern under the unchanged Analysis-B semantics (not redefined by the test above).
    expected_b = {"already_incorrect_clean": True, "first_corruption_failure_severity": "already_incorrect_clean",
                  "ever_failed_under_corruption": True, "ever_recovered_after_failure": False}
    for key, value in expected_b.items():
        require(e[key] == value, f"W,C,C,W Analysis-B semantics: {key} = {e[key]!r}, expected {value!r}.")

    for tokens, bucket in ((1, "1"), (2, "2-4"), (4, "2-4"), (5, "5+"), (16, "5+")):
        require(length_bucket(tokens) == bucket, f"length_bucket({tokens}) != {bucket!r}.")
    for (a, b), code in TRANSITION_TYPES.items():
        require(code == ("C" if a else "W") + "->" + ("C" if b else "W"), f"Transition code {code!r}.")

    for n in range(16):
        correct = [bool(n >> (3 - i) & 1) for i in range(4)]
        pattern = "".join("C" if c else "W" for c in correct)
        e = trajectory_events(correct)
        require(e == events_from_pattern(pattern), f"Event derivations disagree for {pattern}.")
        # Recovery never erases an earlier failure.
        require((e["first_failure_stage"] == "none") == all(correct), f"{pattern}: first failure erased.")
        require(e["ever_failed_under_corruption"] == (e["number_of_C_to_W_transitions"] > 0), pattern)
        require(not e["ever_failed_under_corruption"] or e["any_corrupted_stage_incorrect"], pattern)
        if correct[0]:
            require(e["first_c_to_w_severity"] == e["first_failure_stage"], pattern)
    return {"wcw_new": expected_new, "wcw_b": expected_b, "patterns": 16}


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------

def build(rows: list) -> tuple:
    index = {(r["family"], r["severity"], r["image_id"], r["question_id"]): r for r in rows}
    samples = [(r["image_id"], r["question_id"]) for r in rows if r["family"] == "clean"]
    require(len(samples) == EXPECTED["samples"] and len(set(samples)) == EXPECTED["samples"],
            "Expected exactly 20 unique clean image/question pairs.")
    require({(r["image_id"], r["question_id"]) for r in rows} == set(samples),
            "A corrupted condition refers to a non-clean sample.")
    require(sorted({r["family"] for r in rows} - {"clean"}) == sorted(FAMILIES), "Expected exactly 4 families.")

    long_rows, summary_rows, transition_rows, delta_rows = [], [], [], []
    for tag in MODELS:
        p = f"model_{tag}_"
        for family in FAMILIES:
            for image_id, question_id in samples:
                sources = [index.get(("clean", "clean", image_id, question_id))] + \
                          [index.get((family, s, image_id, question_id)) for s in STAGES[1:]]
                require(all(s is not None for s in sources),
                        f"Missing stage for {tag}/{family}/{image_id}/{question_id}.")
                key = f"{tag}/{family}/{image_id}/{question_id}"
                stage_rows = []
                for stage, src in zip(STAGES, sources):
                    tokens = int(src[p + "num_non_special_answer_tokens"])
                    row = {
                        "trajectory_key": key,
                        "model": tag,
                        "model_id": src[p + "id"],
                        "model_revision": src[p + "revision"],
                        "image_id": image_id,
                        "question_id": question_id,
                        "question": src["question"],
                        "ground_truth": src["ground_truth"],
                        "family": family,
                        "source_condition_key": src["condition_key"],
                        "source_condition_index": int(src["condition_index"]),
                        "is_shared_clean_baseline": stage == "clean",
                        "stage": stage,
                        "severity_index": SEVERITY_INDEX[stage],
                        "corruption": src["corruption"] or None,
                        **{name: (src[name] or None) for name in ALL_PARAMS},
                        "generated_answer": src[p + "generated_answer"],
                        "normalized_prediction": src[p + "normalized_prediction"],
                        "normalized_ground_truth": src[p + "normalized_ground_truth"],
                        "is_correct": parse_bool(src[p + "is_correct"]),
                        "num_non_special_answer_tokens": tokens,
                        "answer_length_bucket": length_bucket(tokens),
                        "is_5plus_tokens": tokens >= 5,
                        **{m: parse_metric(src[p + m]) for m in METRICS},
                    }
                    if stage == "clean":
                        row["answer_changed_from_clean"] = False
                        row["answer_changed_from_previous"] = None
                        row["transition_from_previous"] = None
                        for m in METRICS:
                            row[f"delta_{m}_from_clean"] = 0.0
                            row[f"delta_{m}_from_previous"] = None
                    else:
                        clean, prev = stage_rows[0], stage_rows[-1]
                        row["answer_changed_from_clean"] = row["normalized_prediction"] != clean["normalized_prediction"]
                        row["answer_changed_from_previous"] = row["normalized_prediction"] != prev["normalized_prediction"]
                        row["transition_from_previous"] = TRANSITION_TYPES[(prev["is_correct"], row["is_correct"])]
                        for m in METRICS:
                            row[f"delta_{m}_from_clean"] = row[m] - clean[m]
                            row[f"delta_{m}_from_previous"] = row[m] - prev[m]
                    stage_rows.append({c: row[c] for c in LONG_COLUMNS})
                long_rows.extend(stage_rows)

                correct = [r["is_correct"] for r in stage_rows]
                summary = {
                    "trajectory_key": key, "model": tag,
                    "model_id": stage_rows[0]["model_id"], "model_revision": stage_rows[0]["model_revision"],
                    "image_id": image_id, "question_id": question_id, "family": family,
                    "correctness_pattern": "".join("C" if c else "W" for c in correct),
                    **{f"{s}_correct": c for s, c in zip(STAGES, correct)},
                    "final_severe_correct": correct[3],
                    **trajectory_events(correct),
                }
                summary_rows.append({c: summary[c] for c in SUMMARY_COLUMNS})

                for i in (1, 2, 3):
                    a, b = stage_rows[i - 1], stage_rows[i]
                    ttype = TRANSITION_TYPES[(a["is_correct"], b["is_correct"])]
                    t = {
                        "transition_key": f"{key}/{a['stage']}->{b['stage']}",
                        "transition_index": i, "model": tag, "trajectory_key": key, "family": family,
                        "image_id": image_id, "question_id": question_id,
                        "from_stage": a["stage"], "to_stage": b["stage"],
                        "from_correct": a["is_correct"], "to_correct": b["is_correct"],
                        "transition_type": ttype, "analysis_b_transition_label": ANALYSIS_B_LABELS[ttype],
                        "normalized_prediction_from": a["normalized_prediction"],
                        "normalized_prediction_to": b["normalized_prediction"],
                        "answer_changed": a["normalized_prediction"] != b["normalized_prediction"],
                        "tokens_from": a["num_non_special_answer_tokens"],
                        "tokens_to": b["num_non_special_answer_tokens"],
                        "length_bucket_from": a["answer_length_bucket"],
                        "length_bucket_to": b["answer_length_bucket"],
                        "length_bucket_changed": a["answer_length_bucket"] != b["answer_length_bucket"],
                    }
                    for m in METRICS:
                        t[f"{m}_from"], t[f"{m}_to"] = a[m], b[m]
                        t[f"delta_{m}"] = b[m] - a[m]
                    transition_rows.append({c: t[c] for c in TRANSITION_COLUMNS})
                    for m in METRICS:
                        delta_rows.append({
                            "model": tag, "trajectory_key": key, "transition_key": t["transition_key"],
                            "transition_index": i, "family": family, "image_id": image_id,
                            "question_id": question_id, "from_stage": a["stage"], "to_stage": b["stage"],
                            "transition_type": ttype, "metric": m,
                            "from_value": a[m], "to_value": b[m], "delta": b[m] - a[m],
                        })
    return long_rows, summary_rows, transition_rows, delta_rows


# --------------------------------------------------------------------------
# Serialization
# --------------------------------------------------------------------------

def cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    return str(value)


def render_csv(columns: list, rows: list) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([cell(row[c]) for c in columns])
    return buffer.getvalue()


def parse_cell(column: str, value: str):
    if value == "":
        return None
    if column in BOOL_COLUMNS:
        return parse_bool(value)
    if column in INT_COLUMNS:
        return int(value)
    if column in FLOAT_COLUMNS:
        return float(value)
    return value


def parse_csv(text: str, columns: list) -> list:
    reader = csv.DictReader(io.StringIO(text))
    require(reader.fieldnames == columns, "Rendered CSV header mismatch.")
    return [{c: parse_cell(c, r[c]) for c in columns} for r in reader]


# --------------------------------------------------------------------------
# Validation of the rendered outputs
# --------------------------------------------------------------------------

def validate(source_rows: list, texts: dict, stats: Counter) -> None:
    long_rows = parse_csv(texts["trajectory_long.csv"], LONG_COLUMNS)
    summary = parse_csv(texts["trajectory_summary.csv"], SUMMARY_COLUMNS)
    transitions = parse_csv(texts["correctness_transitions.csv"], TRANSITION_COLUMNS)
    deltas = parse_csv(texts["metric_transition_deltas.csv"], METRIC_DELTA_COLUMNS)
    source = {r["condition_key"]: r for r in source_rows}

    # Cardinalities
    require(len(long_rows) == EXPECTED["long"], f"trajectory_long has {len(long_rows)} rows.")
    require(len(summary) == EXPECTED["trajectories"], f"trajectory_summary has {len(summary)} rows.")
    require(len(transitions) == EXPECTED["transitions"], f"correctness_transitions has {len(transitions)} rows.")
    require(len(deltas) == EXPECTED["metric_deltas"], f"metric_transition_deltas has {len(deltas)} rows.")
    keys = [s["trajectory_key"] for s in summary]
    require(len(set(keys)) == EXPECTED["trajectories"], "Duplicate trajectory keys.")
    per_model = Counter(s["model"] for s in summary)
    per_model_family = Counter((s["model"], s["family"]) for s in summary)
    require(dict(per_model) == {m: EXPECTED["per_model"] for m in MODELS}, f"Per-model counts {dict(per_model)}.")
    require(set(per_model_family.values()) == {EXPECTED["per_model_family"]} and len(per_model_family) == 8,
            f"Per-model/family counts {dict(per_model_family)}.")
    require(len({(s["image_id"], s["question_id"]) for s in summary}) == EXPECTED["samples"], "Sample count.")
    stats.update({"per_model": dict(per_model), "per_model_family": dict(per_model_family)})

    by_traj = {}
    for r in long_rows:
        by_traj.setdefault(r["trajectory_key"], []).append(r)
    require(list(by_traj) == keys, "trajectory_long and trajectory_summary keys/order differ.")
    for key, stage_rows in by_traj.items():
        require([r["stage"] for r in stage_rows] == STAGES, f"{key}: stages are not clean/mild/medium/severe once.")
        require([r["severity_index"] for r in stage_rows] == [0, 1, 2, 3], f"{key}: severity_index.")

    # Source fidelity, stage fields, parameters, format context, normalization
    usage = Counter()
    for r in long_rows:
        src = source.get(r["source_condition_key"])
        require(src is not None, f"{r['trajectory_key']}: unknown source condition.")
        p = f"model_{r['model']}_"
        usage[(r["model"], r["source_condition_key"])] += 1
        require(r["source_condition_index"] == int(src["condition_index"]), "source_condition_index.")
        expected_family = "clean" if r["stage"] == "clean" else r["family"]
        require((src["family"], src["severity"]) == (expected_family, r["stage"]), f"{r['trajectory_key']}: source stage.")
        require(r["trajectory_key"] == f"{r['model']}/{r['family']}/{r['image_id']}/{r['question_id']}", "trajectory_key.")
        require(r["is_shared_clean_baseline"] == (r["stage"] == "clean"), "is_shared_clean_baseline.")
        for field, src_field in (("image_id", "image_id"), ("question_id", "question_id"), ("question", "question"),
                                 ("ground_truth", "ground_truth"), ("model_id", p + "id"),
                                 ("model_revision", p + "revision"), ("generated_answer", p + "generated_answer"),
                                 ("normalized_prediction", p + "normalized_prediction"),
                                 ("normalized_ground_truth", p + "normalized_ground_truth")):
            require(r[field] == src[src_field], f"{r['trajectory_key']}/{r['stage']}: {field} differs from source.")
        require(r["is_correct"] == parse_bool(src[p + "is_correct"]), "is_correct differs from source.")
        require(normalize_answer(r["generated_answer"]) == r["normalized_prediction"], "normalize_answer (prediction).")
        require(normalize_answer(r["ground_truth"]) == r["normalized_ground_truth"], "normalize_answer (ground truth).")
        require(r["is_correct"] == (r["normalized_prediction"] == r["normalized_ground_truth"]),
                f"{r['trajectory_key']}/{r['stage']}: correctness not reproduced by the frozen rule.")
        stats["correctness_reproduced"] += 1
        if r["stage"] == "clean":
            require(r["corruption"] is None and all(r[q] is None for q in ALL_PARAMS), "clean stage parameters.")
        else:
            require(r["corruption"] == src["corruption"], "corruption string differs from source.")
            for q in ALL_PARAMS:
                expected = src[q] if q in PARAMS[r["family"]] else ""
                require(cell(r[q]) == expected and (q not in PARAMS[r["family"]] or expected != ""),
                        f"{r['trajectory_key']}/{r['stage']}: parameter {q}.")
        tokens = r["num_non_special_answer_tokens"]
        require(tokens == int(src[p + "num_non_special_answer_tokens"]) and tokens >= 1, "token count.")
        # Independent of length_bucket(): 1 / 2-4 / 5+.
        expected_bucket = "1" if tokens == 1 else ("2-4" if tokens <= 4 else "5+")
        require(r["answer_length_bucket"] == expected_bucket and r["is_5plus_tokens"] == (tokens >= 5),
                f"{r['trajectory_key']}/{r['stage']}: answer-length bucket disagrees with token count {tokens}.")
        for m in METRICS:
            require(math.isfinite(r[m]) and r[m] == float(src[p + m]), f"{m} not finite or differs from source.")
        for col in LONG_COLUMNS:
            if any(term in col.lower() for term in FORBIDDEN_COLUMN_TERMS):
                raise TrajectoryError(f"Forbidden column {col}.")

    # Clean reuse
    clean_uses = {v for (m, k), v in usage.items() if k.startswith("clean/")}
    corrupted_uses = {v for (m, k), v in usage.items() if not k.startswith("clean/")}
    require(clean_uses == {4}, f"Clean source conditions used {clean_uses} times per model; expected 4.")
    require(corrupted_uses == {1}, f"Corrupted source conditions used {corrupted_uses} times per model; expected 1.")
    require(len(usage) == EXPECTED["model_conditions"] and
            {k for _, k in usage} == set(source), "Used (model, source condition) pairs != 520.")
    family_specific = {"trajectory_key", "family"}
    clean_groups = {}
    for r in long_rows:
        if r["stage"] == "clean":
            clean_groups.setdefault((r["model"], r["image_id"], r["question_id"]), []).append(r)
    for group_key, group in clean_groups.items():
        require(sorted(r["family"] for r in group) == sorted(FAMILIES), f"{group_key}: clean not reused once per family.")
        for col in LONG_COLUMNS:
            if col not in family_specific:
                require(len({cell(r[col]) for r in group}) == 1, f"{group_key}: clean rows differ in {col}.")
        stats["clean_groups_identical"] += 1
    for r in long_rows:
        if r["stage"] == "mild":
            for m in METRICS:
                require(r[f"delta_{m}_from_previous"] == r[f"delta_{m}_from_clean"],
                        f"{r['trajectory_key']}: mild delta_from_previous != delta_from_clean for {m}.")
                stats["mild_delta_identities"] += 1

    # Answer-change fields, stage transitions, literal deltas
    for key, stage_rows in by_traj.items():
        clean = stage_rows[0]
        require(clean["answer_changed_from_clean"] is False and clean["answer_changed_from_previous"] is None
                and clean["transition_from_previous"] is None, f"{key}: clean-stage conventions.")
        for m in METRICS:
            require(clean[f"delta_{m}_from_clean"] == 0.0 and clean[f"delta_{m}_from_previous"] is None,
                    f"{key}: clean-stage delta conventions.")
        for i in (1, 2, 3):
            r, prev = stage_rows[i], stage_rows[i - 1]
            require(r["answer_changed_from_clean"] == (r["normalized_prediction"] != clean["normalized_prediction"]),
                    f"{key}/{r['stage']}: answer_changed_from_clean.")
            require(r["answer_changed_from_previous"] == (r["normalized_prediction"] != prev["normalized_prediction"]),
                    f"{key}/{r['stage']}: answer_changed_from_previous.")
            expected_type = ("C" if prev["is_correct"] else "W") + "->" + ("C" if r["is_correct"] else "W")
            require(r["transition_from_previous"] == expected_type, f"{key}/{r['stage']}: transition_from_previous.")
            for m in METRICS:
                require(r[f"delta_{m}_from_clean"] == r[m] - clean[m], f"{key}/{r['stage']}: delta_from_clean {m}.")
                require(r[f"delta_{m}_from_previous"] == r[m] - prev[m], f"{key}/{r['stage']}: delta_from_previous {m}.")
                stats["stage_deltas_checked"] += 2
            stats["answer_change_checked"] += 2

    # Summary events re-derived independently from the correctness pattern
    for s in summary:
        stage_rows = by_traj[s["trajectory_key"]]
        correct = [r["is_correct"] for r in stage_rows]
        pattern = "".join("C" if c else "W" for c in correct)
        require(s["correctness_pattern"] == pattern, f"{s['trajectory_key']}: correctness_pattern.")
        require([s[f"{st}_correct"] for st in STAGES] == correct and s["final_severe_correct"] == correct[3],
                f"{s['trajectory_key']}: stage correctness flags.")
        for col, value in events_from_pattern(pattern).items():
            require(s[col] == value, f"{s['trajectory_key']}: {col} = {s[col]!r}, re-derived {value!r}.")
        for field in ("model_id", "model_revision", "image_id", "question_id", "family", "model"):
            require(s[field] == stage_rows[0][field], f"{s['trajectory_key']}: {field}.")
        stats["events_rederived"] += 1

    # Transitions
    t_index = {}
    for t in transitions:
        require(t["transition_type"] in ANALYSIS_B_LABELS, f"Invalid transition_type {t['transition_type']}.")
        require(t["analysis_b_transition_label"] == ANALYSIS_B_LABELS[t["transition_type"]], "Analysis-B label map.")
        a = by_traj[t["trajectory_key"]][t["transition_index"] - 1]
        b = by_traj[t["trajectory_key"]][t["transition_index"]]
        require(t["transition_key"] == f"{t['trajectory_key']}/{a['stage']}->{b['stage']}", "transition_key.")
        require((t["from_stage"], t["to_stage"]) == (a["stage"], b["stage"]), "transition stages.")
        require((t["from_correct"], t["to_correct"]) == (a["is_correct"], b["is_correct"]), "transition correctness.")
        require(t["transition_type"] == b["transition_from_previous"], "transition_type != stage transition.")
        require((t["normalized_prediction_from"], t["normalized_prediction_to"]) ==
                (a["normalized_prediction"], b["normalized_prediction"]), "transition predictions.")
        require(t["answer_changed"] == b["answer_changed_from_previous"], "transition answer_changed.")
        require((t["tokens_from"], t["tokens_to"], t["length_bucket_from"], t["length_bucket_to"]) ==
                (a["num_non_special_answer_tokens"], b["num_non_special_answer_tokens"],
                 a["answer_length_bucket"], b["answer_length_bucket"]), "transition format context.")
        require(t["length_bucket_changed"] == (t["length_bucket_from"] != t["length_bucket_to"]), "length_bucket_changed.")
        for m in METRICS:
            require((t[f"{m}_from"], t[f"{m}_to"]) == (a[m], b[m]), f"transition {m} from/to.")
            require(t[f"delta_{m}"] == t[f"{m}_to"] - t[f"{m}_from"], f"transition delta {m} not literal.")
            require(t[f"delta_{m}"] == b[f"delta_{m}_from_previous"], f"transition delta {m} != stage delta.")
            stats["transition_deltas_checked"] += 1
        t_index[t["transition_key"]] = t
    require(len(t_index) == EXPECTED["transitions"], "Duplicate transition keys.")
    for d in deltas:
        t = t_index.get(d["transition_key"])
        require(t is not None, "metric delta refers to an unknown transition.")
        for field in ("model", "trajectory_key", "transition_index", "family", "image_id", "question_id",
                      "from_stage", "to_stage", "transition_type"):
            require(d[field] == t[field], f"metric delta {field} differs from its transition.")
        m = d["metric"]
        require(m in METRICS, f"Unknown metric {m}.")
        require((d["from_value"], d["to_value"], d["delta"]) == (t[f"{m}_from"], t[f"{m}_to"], t[f"delta_{m}"]),
                "metric delta values differ from the transition.")
        require(d["delta"] == d["to_value"] - d["from_value"], "metric delta not literal.")
        require(all(math.isfinite(v) for v in (d["from_value"], d["to_value"], d["delta"])), "non-finite delta row.")
    require(Counter((d["transition_key"], d["metric"]) for d in deltas) ==
            Counter({(k, m): 1 for k in t_index for m in METRICS}), "Each transition must have each metric once.")
    for columns in (SUMMARY_COLUMNS, TRANSITION_COLUMNS, METRIC_DELTA_COLUMNS):
        for col in columns:
            require(not any(term in col.lower() for term in FORBIDDEN_COLUMN_TERMS), f"Forbidden column {col}.")

    validate_analysis_b(long_rows, summary, stats)


def validate_analysis_b(long_rows: list, summary: list, stats: Counter) -> None:
    """3B subset must reproduce the committed Analysis B tables, matched by key."""
    ours = {(r["family"], r["image_id"], r["question_id"], r["stage"]): r for r in long_rows if r["model"] == "3b"}
    ours_summary = {(s["family"], s["image_id"], s["question_id"]): s for s in summary if s["model"] == "3b"}
    for family in FAMILIES:
        b_long = list(csv.DictReader(io.StringIO(read_text(ANALYSIS_B[family]["long"]))))
        b_wide = list(csv.DictReader(io.StringIO(read_text(ANALYSIS_B[family]["wide"]))))
        require(len(b_long) == 80 and len(b_wide) == 20, f"{family}: unexpected Analysis B table sizes.")
        for b in b_long:
            r = ours.get((family, b["image_id"], b["question_id"], b["stage"]))
            require(r is not None, f"{family}: Analysis B row {b['image_id']}/{b['question_id']}/{b['stage']} unmatched.")
            where = f"Analysis B {family} {r['trajectory_key']}/{r['stage']}"
            require(b["corruption_family"] == ANALYSIS_B_CORRUPTION[family], f"{where}: corruption_family.")
            require(int(b["stage_index"]) == r["severity_index"], f"{where}: stage_index.")
            for b_col, col in (("question", "question"), ("ground_truth", "ground_truth"),
                               ("generated_answer", "generated_answer"),
                               ("normalized_generated_answer", "normalized_prediction"),
                               ("normalized_ground_truth", "normalized_ground_truth")):
                require(b[b_col] == r[col], f"{where}: {b_col}.")
            require(parse_bool(b["is_correct"]) == r["is_correct"], f"{where}: is_correct.")
            require(parse_bool(b["answer_changed_from_clean"]) == r["answer_changed_from_clean"], f"{where}: change/clean.")
            if r["stage"] == "clean":
                require(b["answer_changed_from_previous"] == "" and
                        b["correctness_transition_from_previous"] == "clean_baseline", f"{where}: clean conventions.")
            else:
                require(parse_bool(b["answer_changed_from_previous"]) == r["answer_changed_from_previous"],
                        f"{where}: change/previous.")
                require(b["correctness_transition_from_previous"] == ANALYSIS_B_LABELS[r["transition_from_previous"]],
                        f"{where}: transition label.")
            for q in PARAMS[family]:
                if q in b:
                    require(b[q] == cell(r[q]), f"{where}: parameter {q}.")
            require(int(b["num_non_special_answer_tokens"]) == r["num_non_special_answer_tokens"], f"{where}: tokens.")
            for m in METRICS:
                require(float(b[m]) == r[m], f"{where}: {m}.")
                require(float(b[f"delta_{m}_from_clean"]) == r[f"delta_{m}_from_clean"], f"{where}: delta_from_clean {m}.")
                if r["stage"] == "clean":
                    require(b[f"delta_{m}_from_previous"] == "", f"{where}: clean delta_from_previous.")
                else:
                    require(float(b[f"delta_{m}_from_previous"]) == r[f"delta_{m}_from_previous"],
                            f"{where}: delta_from_previous {m}.")
            stats["analysis_b_stage_rows"] += 1
        for w in b_wide:
            s = ours_summary.get((family, w["image_id"], w["question_id"]))
            require(s is not None, f"{family}: Analysis B trajectory {w['image_id']}/{w['question_id']} unmatched.")
            where = f"Analysis B {family} {s['trajectory_key']}"
            require(w["first_failure_stage"] == s["first_failure_stage"], f"{where}: first_failure_stage.")
            require(w["first_corruption_failure_severity"] == s["first_corruption_failure_severity"],
                    f"{where}: first_corruption_failure_severity.")
            require((w["first_corruption_failure_severity"] == "already_incorrect_clean") == s["already_incorrect_clean"],
                    f"{where}: already_incorrect_clean.")
            for col in ("ever_failed_under_corruption", "ever_recovered_after_failure", "final_severe_correct"):
                require(parse_bool(w[col]) == s[col], f"{where}: {col}.")
            stats["analysis_b_event_records"] += 1
    require(stats["analysis_b_stage_rows"] == 320 and stats["analysis_b_event_records"] == 80,
            "Analysis B reproduction did not cover 320 stage rows and 80 event records.")


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render_report(digest: str, texts: dict, stats: Counter, tests: dict) -> str:
    L = [
        "# 3B <-> 7B trajectory dataset: validation",
        "",
        "Generated by `scripts/build_3b_7b_trajectories.py`. Representation construction and",
        "validation record only: it contains no aggregate event statistics, no model or family",
        "comparison and no predictive early-warning evaluation.",
        "",
        "## Source",
        "",
        f"- `{PAIRED_CSV.as_posix()}`: tracked, unmodified at HEAD, 260 rows, 260 unique condition keys,",
        "  the 49 canonical columns; image_id/question_id read as strings (leading zeros kept).",
        f"- SHA-256 `{digest}`, equal to the value recorded in `{PAIRING_REPORT.as_posix()}`.",
        "- No other scientific input. The committed Analysis B tables",
        "  (`results/<family>_analysis/trajectory_long.csv`, `trajectory_wide.csv`) are read only to",
        "  validate the 3B subset.",
        "",
        "## Outputs",
        "",
        "| File | Rows | SHA-256 (LF bytes) |",
        "|---|---|---|",
    ]
    for name, n in (("trajectory_long.csv", EXPECTED["long"]), ("trajectory_summary.csv", EXPECTED["trajectories"]),
                    ("correctness_transitions.csv", EXPECTED["transitions"]),
                    ("metric_transition_deltas.csv", EXPECTED["metric_deltas"])):
        L.append(f"| `{name}` | {n} | `{sha256_text(texts[name])}` |")
    pmf = stats["per_model_family"]
    L += [
        "",
        "## Structure and cardinality",
        "",
        "- 20 samples x 4 families (blur, dark, noise, jpeg) x 2 models = 160 trajectories;",
        f"  per model {stats['per_model']['3b']} (3b) / {stats['per_model']['7b']} (7b); per model/family:",
        "  " + ", ".join(f"{m}/{f} {pmf[(m, f)]}" for m in MODELS for f in FAMILIES) + ".",
        "- Every trajectory has clean, mild, medium, severe exactly once (severity_index 0-3).",
        "- trajectory_long 640 rows; trajectory_summary 160; correctness_transitions 480",
        "  (clean->mild, mild->medium, medium->severe); metric_transition_deltas 2400 (480 x 5 metrics).",
        "- `trajectory_key` = `model/family/image_id/question_id`; transition_key =",
        "  `trajectory_key/from->to`. Order: model (3b, 7b), family (blur, dark, noise, jpeg), sample",
        "  in the frozen clean order of the paired dataset, stage.",
        "",
        "## Clean-baseline reuse",
        "",
        "- Each model/sample clean source condition is used exactly 4 times (once per family);",
        "  each corrupted source condition exactly once per model; the used (model, source",
        "  condition) pairs are exactly the 520 = 2 x 260 paired cells.",
        f"- For all {stats['clean_groups_identical']} model/sample groups the four clean stage rows are identical in",
        "  every column except `trajectory_key` and `family`; all carry `is_shared_clean_baseline = True`.",
        f"- Mild `delta_<m>_from_previous` == `delta_<m>_from_clean` exactly: {stats['mild_delta_identities']} of 800 checks.",
        "",
        "## Event definitions",
        "",
        "Correctness is the frozen exact-match rule. Stages clean=0, mild=1, medium=2, severe=3;",
        "transitions are adjacent only and typed `C->C`, `C->W`, `W->W`, `W->C`",
        "(`analysis_b_transition_label`: stable_correct, failure, stable_incorrect, recovery).",
        "",
        "New explicit fields:",
        "",
        "| Field | Meaning | Values |",
        "|---|---|---|",
        "| `first_failure_stage` | earliest incorrect stage | clean, mild, medium, severe, none |",
        "| `first_c_to_w_severity` | earliest corrupted stage reached by a C->W transition | mild, medium, severe, none |",
        "| `any_corrupted_stage_incorrect` | any of mild/medium/severe incorrect | True/False |",
        "| `has_recovery` | any adjacent W->C | True/False |",
        "| `first_recovery_stage` | to-stage of the earliest W->C | mild, medium, severe, none |",
        "| `number_of_C_to_W_transitions`, `number_of_W_to_C_transitions` | counts over the 3 transitions | 0-3 |",
        "",
        "Analysis-B-compatible fields (existing semantics, names not redefined):",
        "",
        "| Field | Meaning |",
        "|---|---|",
        "| `already_incorrect_clean` | clean stage incorrect |",
        "| `first_corruption_failure_severity` | `already_incorrect_clean` if clean is incorrect, else `first_failure_stage` |",
        "| `ever_failed_under_corruption` | any C->W transition |",
        "| `ever_recovered_after_failure` | a W->C that occurs after a C->W |",
        "",
        "The two sets differ by design when the clean stage is incorrect (e.g. W,C,C,W). Recovery never",
        "erases an earlier failure: `first_failure_stage` and the C->W count are never reset.",
        "",
        "Unit tests (run on every build):",
        "",
        "- W,C,C,W, new fields: " + ", ".join(f"`{k}` = {v}" for k, v in tests["wcw_new"].items()) + ".",
        "- W,C,C,W, Analysis-B semantics (unchanged): " + ", ".join(f"`{k}` = {v}" for k, v in tests["wcw_b"].items()) + ".",
        "- `length_bucket` boundaries (1 -> 1; 2, 4 -> 2-4; 5, 16 -> 5+) and the four transition codes. Output",
        "  buckets and transition types are validated independently of the builder's own helpers.",
        f"- All {tests['patterns']} C/W patterns: the builder's derivation equals an independent derivation from the",
        "  pattern string; invariants hold (no erased failure; `ever_failed_under_corruption` iff a C->W; a",
        "  C->W implies `any_corrupted_stage_incorrect`; with clean correct, `first_c_to_w_severity` equals",
        "  `first_failure_stage`).",
        f"- All {stats['events_rederived']} trajectory summaries equal the independent re-derivation from their",
        "  `correctness_pattern`.",
        "",
        "## Analysis B reproduction (3B subset, matched by key)",
        "",
        f"- {stats['analysis_b_stage_rows']} of 320 3B stage rows reproduce the committed Analysis B trajectory_long",
        "  exactly: generated and normalized answers, is_correct, answer-change flags, transition labels,",
        "  stage index, family parameters, token counts, all five metrics, delta_from_clean and",
        "  delta_from_previous (including the clean-stage conventions). 0 mismatches.",
        f"- {stats['analysis_b_event_records']} of 80 3B trajectory event records reproduce Analysis B exactly:",
        "  first_failure_stage, first_corruption_failure_severity, ever_failed_under_corruption,",
        "  ever_recovered_after_failure, final_severe_correct (and already_incorrect_clean). 0 mismatches.",
        "",
        "## Numerical and field integrity",
        "",
        "- All 640 stage rows equal their source cells (IDs, text, model id/revision, answers, correctness,",
        "  token counts, metrics, corruption string and parameters; clean stage has empty corruption",
        "  and parameters).",
        f"- Frozen `normalize_answer` reproduces normalized fields and correctness for {stats['correctness_reproduced']} of 640 stage rows.",
        f"- Answer-change fields re-derived from normalized predictions: {stats['answer_change_checked']} checks, 0 mismatches.",
        f"- Stage deltas are literal subtraction (current - reference): {stats['stage_deltas_checked']} checks; clean",
        "  delta_from_clean = 0.0 and delta_from_previous empty.",
        f"- Transition deltas are literal (to - from) and equal the stage delta_from_previous: {stats['transition_deltas_checked']}",
        "  checks; metric_transition_deltas equals the transition table for all 2400 rows.",
        "- All metric values and deltas finite; token counts >= 1; `answer_length_bucket` (1, 2-4, 5+) and",
        "  `is_5plus_tokens` agree with the token count; `length_bucket_changed` agrees with the buckets.",
        "- No column name contains warning, risk, threshold, alarm, semantic, AUROC, calibration or score.",
        "- The builder imports no model-inference code (torch/transformers not loaded) and reads no",
        "  FAU path, model weight or untracked file.",
        "- All checks run on the serialized CSV text re-parsed, so they validate what is written.",
        "",
        "## Determinism",
        "",
        "- Outputs are LF-terminated and contain no timestamps.",
        "- `python scripts/build_3b_7b_trajectories.py --check` rebuilds in memory and requires every",
        "  output to be byte-identical (CRLF-normalized) to the committed files.",
        "",
        "## Scope statements",
        "",
        "- Frozen exact-match correctness remains primary; `is_correct` is copied from the paired dataset",
        "  and re-validated, never changed.",
        "- No semantic relabeling occurred. Answer-length fields are format context only; a 5+ token",
        "  answer is not labelled a formatting error or semantically correct.",
        "- No predictive warning evaluation, threshold, AUROC, precision/recall, lead time, risk",
        "  coverage, EWMA/CUSUM or aggregate event analysis was performed.",
        "",
    ]
    return "\n".join(L)


def main() -> None:
    args = parse_args()
    require(Path.cwd().samefile(REPO_ROOT), f"Run from the repository root ({REPO_ROOT}).")
    require_committed([PAIRED_CSV, PAIRING_REPORT, Path("scripts/analyze_blur_trajectories.py"),
                       Path("scripts/build_3b_7b_paired_dataset.py")]
                      + [p for f in FAMILIES for p in ANALYSIS_B[f].values()])
    tests = unit_tests()
    source_rows, digest = load_source()
    long_rows, summary_rows, transition_rows, delta_rows = build(source_rows)
    texts = {
        "trajectory_long.csv": render_csv(LONG_COLUMNS, long_rows),
        "trajectory_summary.csv": render_csv(SUMMARY_COLUMNS, summary_rows),
        "correctness_transitions.csv": render_csv(TRANSITION_COLUMNS, transition_rows),
        "metric_transition_deltas.csv": render_csv(METRIC_DELTA_COLUMNS, delta_rows),
    }
    stats = Counter()
    validate(source_rows, texts, stats)
    loaded = {"torch", "transformers"} & set(sys.modules)
    require(not loaded, f"Model-inference modules loaded: {sorted(loaded)}.")
    texts["TRAJECTORY_VALIDATION.md"] = render_report(digest, texts, stats, tests)

    out_dir = REPO_ROOT / OUTPUT_DIR
    if args.check:
        existing = {p.name for p in out_dir.iterdir() if p.is_file()} if out_dir.is_dir() else set()
        require(existing == set(texts), f"Output file set differs: {sorted(existing ^ set(texts))}.")
        for name, text in texts.items():
            on_disk = (out_dir / name).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
            require(on_disk == text, f"{OUTPUT_DIR / name} differs from a fresh build.")
        print(f"CHECK OK: {len(texts)} outputs equal a fresh build.")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, text in texts.items():
            with open(out_dir / name, "w", encoding="utf-8", newline="") as f:
                f.write(text)
        print(f"Wrote {len(texts)} files to {OUTPUT_DIR.as_posix()}/")
    print(f"source sha256={digest} long={len(long_rows)} summary={len(summary_rows)} "
          f"transitions={len(transition_rows)} metric_deltas={len(delta_rows)} "
          f"analysis_b_rows={stats['analysis_b_stage_rows']} analysis_b_events={stats['analysis_b_event_records']}")


if __name__ == "__main__":
    try:
        main()
    except TrajectoryError as exc:
        print(f"TRAJECTORY BUILD FAILED: {exc}", file=sys.stderr)
        sys.exit(1)

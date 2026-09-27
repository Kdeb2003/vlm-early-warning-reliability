from pathlib import Path
import json
import re
import string

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

CLEAN_CSV = Path("results/clean_analysis/uncertainty_metrics.csv")
BLUR_SUMMARY = Path("results/blur_pilot/summary.csv")
BLUR_MANIFEST = Path("data/pilot/blur_manifest.csv")

BLUR_JSON_ROOT = Path("results/blur_pilot")

OUTPUT_DIR = Path("results/blur_analysis")
LONG_OUTPUT = OUTPUT_DIR / "trajectory_long.csv"
WIDE_OUTPUT = OUTPUT_DIR / "trajectory_wide.csv"
VALIDATION_OUTPUT = OUTPUT_DIR / "validation_summary.json"


# ============================================================
# FROZEN SETTINGS
# ============================================================

CONDITIONS = ["clean", "mild", "medium", "severe"]

SEVERITY_RANK = {
    "clean": 0,
    "mild": 1,
    "medium": 2,
    "severe": 3,
}

BLUR_RADIUS = {
    "clean": 0,
    "mild": 1,
    "medium": 3,
    "severe": 5,
}

CONTINUOUS_METRICS = [
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
]

ALL_METRICS = CONTINUOUS_METRICS + [
    "num_non_special_answer_tokens"
]


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_answer(value):
    """
    Frozen answer normalization:
    1. lowercase
    2. trim whitespace
    3. remove punctuation
    4. collapse internal whitespace
    5. exact string comparison
    """
    text = str(value).lower().strip()
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )
    text = re.sub(r"\s+", " ", text)
    return text


# ============================================================
# HELPERS
# ============================================================

def sample_key(df):
    return (
        df["image_id"].astype(str)
        + "_"
        + df["question_id"].astype(str)
    )


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def values_match(a, b, tolerance=1e-9):
    """
    Compare numeric values using tight floating point tolerance.
    Compare non-numeric values as strings.
    """
    try:
        a_float = float(a)
        b_float = float(b)

        return np.isclose(
            a_float,
            b_float,
            rtol=1e-9,
            atol=tolerance,
        )

    except (TypeError, ValueError):
        return str(a) == str(b)


# ============================================================
# LOAD DATA
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

clean = pd.read_csv(
    CLEAN_CSV,
    dtype={
        "image_id": str,
        "question_id": str,
    },
)

blur = pd.read_csv(
    BLUR_SUMMARY,
    dtype={
        "image_id": str,
        "question_id": str,
    },
)

manifest = pd.read_csv(
    BLUR_MANIFEST,
    dtype={
        "image_id": str,
        "question_id": str,
    },
)


# ============================================================
# BASIC SOURCE VALIDATION
# ============================================================

if len(clean) != 20:
    raise ValueError(
        f"STOP: Expected 20 clean samples, found {len(clean)}"
    )

if len(blur) != 60:
    raise ValueError(
        f"STOP: Expected 60 blur rows, found {len(blur)}"
    )

if len(manifest) != 60:
    raise ValueError(
        f"STOP: Expected 60 manifest rows, found {len(manifest)}"
    )


# ============================================================
# PREPARE CLEAN ROWS
# ============================================================

clean_long = clean.copy()

clean_long["condition"] = "clean"
clean_long["severity_rank"] = 0
clean_long["corruption"] = "clean"
clean_long["blur_radius"] = 0

clean_long["normalized_ground_truth"] = (
    clean_long["ground_truth"].apply(normalize_answer)
)

clean_long["normalized_prediction"] = (
    clean_long["generated_answer"].apply(normalize_answer)
)

clean_long["correct"] = (
    clean_long["normalized_ground_truth"]
    == clean_long["normalized_prediction"]
)


# ============================================================
# HARD GATE: CLEAN MUST BE 17 / 3
# ============================================================

clean_correct = int(clean_long["correct"].sum())
clean_incorrect = int((~clean_long["correct"]).sum())

if clean_correct != 17 or clean_incorrect != 3:
    raise ValueError(
        "STOP: Clean correctness mismatch. "
        f"Expected 17 correct / 3 incorrect, "
        f"found {clean_correct} / {clean_incorrect}"
    )


# ============================================================
# PREPARE BLUR ROWS
# ============================================================

blur_long = blur.copy()

blur_long["condition"] = blur_long["severity"]

blur_long["severity_rank"] = (
    blur_long["condition"].map(SEVERITY_RANK)
)

if blur_long["severity_rank"].isna().any():
    bad = blur_long.loc[
        blur_long["severity_rank"].isna(),
        "condition"
    ].unique()

    raise ValueError(
        f"STOP: Unknown blur severity values: {bad}"
    )

blur_long["normalized_ground_truth"] = (
    blur_long["ground_truth"].apply(normalize_answer)
)

blur_long["normalized_prediction"] = (
    blur_long["generated_answer"].apply(normalize_answer)
)

blur_long["correct"] = (
    blur_long["normalized_ground_truth"]
    == blur_long["normalized_prediction"]
)


# ============================================================
# VALIDATE BLUR SUMMARY AGAINST MANIFEST
# ============================================================

manifest_check = blur_long.merge(
    manifest[
        [
            "image_id",
            "question_id",
            "question",
            "ground_truth",
            "severity",
            "blur_radius",
        ]
    ],
    left_on=[
        "image_id",
        "question_id",
        "condition",
    ],
    right_on=[
        "image_id",
        "question_id",
        "severity",
    ],
    suffixes=("_result", "_manifest"),
    how="outer",
    indicator=True,
)

if not (manifest_check["_merge"] == "both").all():
    raise ValueError(
        "STOP: Blur summary does not align completely "
        "with blur_manifest.csv"
    )

for field in ["question", "ground_truth", "blur_radius"]:

    left = f"{field}_result"
    right = f"{field}_manifest"

    if field == "blur_radius":

        mismatch = ~np.isclose(
            manifest_check[left].astype(float),
            manifest_check[right].astype(float),
        )

    else:

        mismatch = (
            manifest_check[left].astype(str)
            != manifest_check[right].astype(str)
        )

    if mismatch.any():
        raise ValueError(
            f"STOP: Manifest mismatch detected for {field}"
        )


# ============================================================
# VALIDATE ALL 60 BLUR ROWS AGAINST JSON FILES
# ============================================================

blur_json_match_count = 0

FIELDS_TO_CHECK = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "severity",
    "blur_radius",
    "generated_answer",
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
    "num_non_special_answer_tokens",
]

for _, row in blur.iterrows():

    severity = row["severity"]

    json_path = (
        BLUR_JSON_ROOT
        / severity
        / f"{row['image_id']}_{row['question_id']}.json"
    )

    if not json_path.exists():
        raise ValueError(
            f"STOP: Missing JSON file: {json_path}"
        )

    data = load_json(json_path)

    for field in FIELDS_TO_CHECK:

        if field not in data:
            raise ValueError(
                f"STOP: {field} missing in {json_path}"
            )

        if not values_match(row[field], data[field]):
            raise ValueError(
                f"STOP: JSON/summary mismatch\n"
                f"File: {json_path}\n"
                f"Field: {field}\n"
                f"CSV: {row[field]}\n"
                f"JSON: {data[field]}"
            )

    blur_json_match_count += 1


# ============================================================
# BUILD LONG TABLE
# ============================================================

required_columns = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "corruption",
    "condition",
    "severity_rank",
    "blur_radius",
    "generated_answer",
    "normalized_ground_truth",
    "normalized_prediction",
    "correct",
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
    "num_non_special_answer_tokens",
]

trajectory_long = pd.concat(
    [
        clean_long[required_columns],
        blur_long[required_columns],
    ],
    ignore_index=True,
)

trajectory_long = trajectory_long.sort_values(
    by=[
        "image_id",
        "question_id",
        "severity_rank",
    ]
).reset_index(drop=True)


# ============================================================
# LONG-TABLE VALIDATION
# ============================================================

if len(trajectory_long) != 80:
    raise ValueError(
        f"STOP: Long table should contain 80 rows, "
        f"found {len(trajectory_long)}"
    )

condition_counts = (
    trajectory_long["condition"]
    .value_counts()
    .to_dict()
)

for condition in CONDITIONS:

    if condition_counts.get(condition, 0) != 20:
        raise ValueError(
            f"STOP: Expected 20 {condition} rows, "
            f"found {condition_counts.get(condition, 0)}"
        )

trajectory_long["sample_key"] = sample_key(
    trajectory_long
)

unique_samples = trajectory_long["sample_key"].nunique()

if unique_samples != 20:
    raise ValueError(
        f"STOP: Expected 20 unique samples, "
        f"found {unique_samples}"
    )

sample_counts = (
    trajectory_long.groupby("sample_key")
    .size()
)

if not (sample_counts == 4).all():
    raise ValueError(
        "STOP: Every sample must appear exactly four times"
    )

duplicate_count = int(
    trajectory_long.duplicated(
        subset=[
            "image_id",
            "question_id",
            "condition",
        ]
    ).sum()
)

if duplicate_count != 0:
    raise ValueError(
        f"STOP: Found {duplicate_count} "
        "duplicate sample-condition rows"
    )

expected_conditions = set(CONDITIONS)

missing_condition_count = 0

for _, group in trajectory_long.groupby("sample_key"):

    actual = set(group["condition"])

    missing_condition_count += len(
        expected_conditions - actual
    )

if missing_condition_count != 0:
    raise ValueError(
        f"STOP: Missing condition count = "
        f"{missing_condition_count}"
    )


# ============================================================
# NUMERIC VALIDATION
# ============================================================

nan_inf_count = 0

for metric in CONTINUOUS_METRICS:

    values = pd.to_numeric(
        trajectory_long[metric],
        errors="coerce",
    )

    invalid = (
        values.isna()
        | ~np.isfinite(values)
    )

    nan_inf_count += int(invalid.sum())

if nan_inf_count != 0:
    raise ValueError(
        f"STOP: Found {nan_inf_count} NaN/Inf metric values"
    )


# ============================================================
# REPRODUCE CLEAN METRICS
# ============================================================

reconstructed_clean = (
    trajectory_long[
        trajectory_long["condition"] == "clean"
    ]
    .sort_values(
        ["image_id", "question_id"]
    )
    .reset_index(drop=True)
)

original_clean = (
    clean
    .sort_values(
        ["image_id", "question_id"]
    )
    .reset_index(drop=True)
)

for metric in ALL_METRICS:

    if not np.allclose(
        reconstructed_clean[metric].astype(float),
        original_clean[metric].astype(float),
        rtol=1e-9,
        atol=1e-12,
    ):
        raise ValueError(
            f"STOP: Clean metric reproduction failed "
            f"for {metric}"
        )

clean_metrics_match = True


# ============================================================
# CREATE WIDE TABLE
# ============================================================

wide_rows = []

for sample_key_value, group in trajectory_long.groupby(
    "sample_key"
):

    group = group.sort_values("severity_rank")

    base = group.iloc[0]

    row = {
        "image_id": base["image_id"],
        "question_id": base["question_id"],
        "question": base["question"],
        "ground_truth": base["ground_truth"],
        "normalized_ground_truth":
            base["normalized_ground_truth"],
    }

    condition_data = {}

    for _, stage in group.iterrows():

        condition = stage["condition"]

        condition_data[condition] = stage

        row[f"{condition}_answer"] = (
            stage["generated_answer"]
        )

        row[
            f"{condition}_normalized_prediction"
        ] = stage["normalized_prediction"]

        row[f"{condition}_correct"] = bool(
            stage["correct"]
        )

        row[f"{condition}_blur_radius"] = (
            stage["blur_radius"]
        )

        for metric in ALL_METRICS:

            row[f"{condition}_{metric}"] = (
                stage[metric]
            )

    clean_stage = condition_data["clean"]

    # --------------------------------------------------------
    # CLEAN-RELATIVE DELTAS
    # --------------------------------------------------------

    for condition in ["mild", "medium", "severe"]:

        stage = condition_data[condition]

        for metric in CONTINUOUS_METRICS:

            row[
                f"delta_{condition}_{metric}"
            ] = (
                float(stage[metric])
                - float(clean_stage[metric])
            )

    # --------------------------------------------------------
    # ANSWER CHANGE FLAGS
    # --------------------------------------------------------

    clean_answer = clean_stage[
        "normalized_prediction"
    ]

    for condition in ["mild", "medium", "severe"]:

        row[
            f"answer_changed_from_clean_{condition}"
        ] = (
            condition_data[condition][
                "normalized_prediction"
            ]
            != clean_answer
        )

    # --------------------------------------------------------
    # FIRST FAILURE SEVERITY
    # --------------------------------------------------------

    clean_ok = bool(
        condition_data["clean"]["correct"]
    )

    mild_ok = bool(
        condition_data["mild"]["correct"]
    )

    medium_ok = bool(
        condition_data["medium"]["correct"]
    )

    severe_ok = bool(
        condition_data["severe"]["correct"]
    )

    if not clean_ok:

        first_failure = "clean"

    elif not mild_ok:

        first_failure = "mild"

    elif not medium_ok:

        first_failure = "medium"

    elif not severe_ok:

        first_failure = "severe"

    else:

        first_failure = "never"

    row["first_failure_severity"] = first_failure

    wide_rows.append(row)


trajectory_wide = pd.DataFrame(wide_rows)

trajectory_wide = trajectory_wide.sort_values(
    ["image_id", "question_id"]
).reset_index(drop=True)


# ============================================================
# WIDE VALIDATION
# ============================================================

if len(trajectory_wide) != 20:
    raise ValueError(
        f"STOP: Wide table should contain 20 rows, "
        f"found {len(trajectory_wide)}"
    )


# ============================================================
# DESCRIPTIVE COUNTS
# ============================================================

correctness_counts = {}

for condition in CONDITIONS:

    subset = trajectory_long[
        trajectory_long["condition"] == condition
    ]

    correct = int(subset["correct"].sum())
    incorrect = int((~subset["correct"]).sum())

    correctness_counts[condition] = {
        "correct": correct,
        "incorrect": incorrect,
    }


first_failure_counts = (
    trajectory_wide["first_failure_severity"]
    .value_counts()
    .reindex(
        ["clean", "mild", "medium", "severe", "never"],
        fill_value=0,
    )
    .astype(int)
    .to_dict()
)


# ============================================================
# SAVE CSV FILES
# ============================================================

trajectory_long.drop(
    columns=["sample_key"]
).to_csv(
    LONG_OUTPUT,
    index=False,
)

trajectory_wide.to_csv(
    WIDE_OUTPUT,
    index=False,
)


# ============================================================
# SAVE VALIDATION SUMMARY
# ============================================================

validation_summary = {

    "clean_correctness": correctness_counts["clean"],

    "mild_correctness": correctness_counts["mild"],

    "medium_correctness": correctness_counts["medium"],

    "severe_correctness": correctness_counts["severe"],

    "first_failure_severity_counts":
        first_failure_counts,

    "trajectory_long_row_count":
        int(len(trajectory_long)),

    "trajectory_wide_row_count":
        int(len(trajectory_wide)),

    "unique_samples":
        int(unique_samples),

    "condition_counts":
        {
            key: int(value)
            for key, value in condition_counts.items()
        },

    "duplicate_sample_condition_count":
        int(duplicate_count),

    "missing_sample_condition_count":
        int(missing_condition_count),

    "nan_inf_count":
        int(nan_inf_count),

    "clean_metrics_match":
        bool(clean_metrics_match),

    "blur_rows_matching_summary_and_json":
        int(blur_json_match_count),

    "blur_summary_json_match":
        blur_json_match_count == 60,

    "files_created": [
        str(LONG_OUTPUT),
        str(WIDE_OUTPUT),
        str(VALIDATION_OUTPUT),
    ],
}

with open(
    VALIDATION_OUTPUT,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        validation_summary,
        f,
        indent=2,
    )


# ============================================================
# FINAL TERMINAL REPORT
# ============================================================

print("\n==========================================")
print("GAUSSIAN BLUR ANALYSIS CHECKPOINT")
print("==========================================")

for condition in CONDITIONS:

    c = correctness_counts[condition]

    print(
        f"{condition.upper():7s}: "
        f"{c['correct']} correct / "
        f"{c['incorrect']} incorrect"
    )

print("\nFirst failure severity:")

for severity in [
    "clean",
    "mild",
    "medium",
    "severe",
    "never",
]:

    print(
        f"{severity:7s}: "
        f"{first_failure_counts.get(severity, 0)}"
    )

print("\nValidation:")

print(
    "Long rows:",
    len(trajectory_long)
)

print(
    "Wide rows:",
    len(trajectory_wide)
)

print(
    "Unique samples:",
    unique_samples
)

print(
    "Duplicates:",
    duplicate_count
)

print(
    "Missing conditions:",
    missing_condition_count
)

print(
    "NaN/Inf:",
    nan_inf_count
)

print(
    "Clean metrics match:",
    clean_metrics_match
)

print(
    "Blur JSON rows matched:",
    blur_json_match_count,
    "/ 60"
)

print("\nCreated:")
print(LONG_OUTPUT)
print(WIDE_OUTPUT)
print(VALIDATION_OUTPUT)

print("\nALL HARD VALIDATION GATES PASSED.")
print("Do not commit or push yet.")
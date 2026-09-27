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
NOISE_CSV = Path("results/noise_pilot/summary.csv")

OUTPUT_DIR = Path("results/noise_analysis")
LONG_OUTPUT = OUTPUT_DIR / "trajectory_long.csv"
WIDE_OUTPUT = OUTPUT_DIR / "trajectory_wide.csv"
VALIDATION_OUTPUT = OUTPUT_DIR / "validation_summary.json"


# ============================================================
# CONSTANTS
# ============================================================

STAGE_ORDER = ["clean", "mild", "medium", "severe"]

STAGE_INDEX = {
    "clean": 0,
    "mild": 1,
    "medium": 2,
    "severe": 3,
}

EXPECTED_NOISE_STD = {
    "clean": 0.0,
    "mild": 10.0,
    "medium": 25.0,
    "severe": 50.0,
}

METRICS = [
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
]


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_answer(value):
    if pd.isna(value):
        return ""

    text = str(value).lower().strip()
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )
    text = re.sub(r"\s+", " ", text)

    return text


# ============================================================
# LOAD DATA
# ============================================================

clean = pd.read_csv(
    CLEAN_CSV,
    dtype={"image_id": str, "question_id": str},
)

noise = pd.read_csv(
    NOISE_CSV,
    dtype={"image_id": str, "question_id": str},
)

if len(clean) != 20:
    raise ValueError(
        f"STOP: Expected 20 clean rows, found {len(clean)}"
    )

if len(noise) != 60:
    raise ValueError(
        f"STOP: Expected 60 noise rows, found {len(noise)}"
    )


# ============================================================
# PREPARE CLEAN
# ============================================================

clean_long = clean.copy()

clean_long["corruption"] = "gaussian_noise"
clean_long["stage"] = "clean"
clean_long["stage_index"] = 0
clean_long["severity"] = "clean"

clean_long["noise_mean"] = 0.0
clean_long["noise_std"] = 0.0
clean_long["noise_seed"] = pd.NA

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
# PREPARE NOISE
# ============================================================

noise_long = noise.copy()

noise_long["stage"] = noise_long["severity"]
noise_long["stage_index"] = (
    noise_long["stage"].map(STAGE_INDEX)
)

if noise_long["stage_index"].isna().any():
    bad = noise_long.loc[
        noise_long["stage_index"].isna(),
        "stage"
    ].unique()

    raise ValueError(
        f"STOP: Unknown noise severity values: {bad}"
    )

noise_long["normalized_ground_truth"] = (
    noise_long["ground_truth"].apply(normalize_answer)
)

noise_long["normalized_prediction"] = (
    noise_long["generated_answer"].apply(normalize_answer)
)

noise_long["correct"] = (
    noise_long["normalized_ground_truth"]
    == noise_long["normalized_prediction"]
)


# ============================================================
# VALIDATE NOISE PARAMETERS
# ============================================================

for stage in ["mild", "medium", "severe"]:

    subset = noise_long[
        noise_long["stage"] == stage
    ]

    expected_std = EXPECTED_NOISE_STD[stage]

    if not np.allclose(
        subset["noise_mean"].astype(float),
        0.0,
    ):
        raise ValueError(
            f"STOP: noise_mean mismatch for {stage}"
        )

    if not np.allclose(
        subset["noise_std"].astype(float),
        expected_std,
    ):
        raise ValueError(
            f"STOP: noise_std mismatch for {stage}"
        )

    if subset["noise_seed"].isna().any():
        raise ValueError(
            f"STOP: Missing noise_seed for {stage}"
        )


# ============================================================
# ALIGN COLUMNS AND COMBINE
# ============================================================

columns = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "corruption",
    "stage",
    "stage_index",
    "severity",
    "noise_mean",
    "noise_std",
    "noise_seed",
    "generated_answer",
    "normalized_ground_truth",
    "normalized_prediction",
    "correct",
    *METRICS,
    "num_non_special_answer_tokens",
]

long_df = pd.concat(
    [
        clean_long[columns],
        noise_long[columns],
    ],
    ignore_index=True,
)

long_df = long_df.sort_values(
    ["image_id", "question_id", "stage_index"]
).reset_index(drop=True)


# ============================================================
# VALIDATE BASIC TRAJECTORY STRUCTURE
# ============================================================

if len(long_df) != 80:
    raise ValueError(
        f"STOP: Expected 80 trajectory rows, found {len(long_df)}"
    )

stage_counts = (
    long_df["stage"]
    .value_counts()
    .reindex(STAGE_ORDER)
)

if not (stage_counts == 20).all():
    raise ValueError(
        f"STOP: Expected 20 rows per stage:\n{stage_counts}"
    )

duplicate_count = int(
    long_df.duplicated(
        ["image_id", "question_id", "stage"]
    ).sum()
)

if duplicate_count != 0:
    raise ValueError(
        f"STOP: Found {duplicate_count} duplicate trajectory rows"
    )

trajectory_counts = long_df.groupby(
    ["image_id", "question_id"]
)["stage"].nunique()

if not (trajectory_counts == 4).all():
    raise ValueError(
        "STOP: At least one sample does not contain all four stages"
    )


# ============================================================
# ADD ANSWER CHANGES, TRANSITIONS AND DELTAS
# ============================================================

for col in [
    "answer_changed_from_clean",
    "answer_changed_from_previous",
    "correctness_transition",
]:
    long_df[col] = pd.NA

for metric in METRICS:
    long_df[f"delta_{metric}_from_clean"] = np.nan
    long_df[f"delta_{metric}_from_previous"] = np.nan


for _, idx in long_df.groupby(
    ["image_id", "question_id"]
).groups.items():

    idx = list(idx)

    group = (
        long_df.loc[idx]
        .sort_values("stage_index")
    )

    clean_prediction = group.iloc[0][
        "normalized_prediction"
    ]

    previous_prediction = None
    previous_correct = None
    previous_metrics = None

    for row_index, row in group.iterrows():

        stage = row["stage"]

        if stage == "clean":
            long_df.at[
                row_index,
                "answer_changed_from_clean"
            ] = False

            long_df.at[
                row_index,
                "answer_changed_from_previous"
            ] = False

            long_df.at[
                row_index,
                "correctness_transition"
            ] = "clean_baseline"

        else:
            current_prediction = row[
                "normalized_prediction"
            ]

            long_df.at[
                row_index,
                "answer_changed_from_clean"
            ] = (
                current_prediction
                != clean_prediction
            )

            long_df.at[
                row_index,
                "answer_changed_from_previous"
            ] = (
                current_prediction
                != previous_prediction
            )

            current_correct = bool(row["correct"])

            if previous_correct and not current_correct:
                transition = "failure"

            elif not previous_correct and current_correct:
                transition = "recovery"

            elif current_correct:
                transition = "stable_correct"

            else:
                transition = "stable_incorrect"

            long_df.at[
                row_index,
                "correctness_transition"
            ] = transition

        for metric in METRICS:

            current_value = float(row[metric])
            clean_value = float(group.iloc[0][metric])

            long_df.at[
                row_index,
                f"delta_{metric}_from_clean"
            ] = current_value - clean_value

            if stage == "clean":
                previous_delta = 0.0
            else:
                previous_delta = (
                    current_value
                    - float(previous_metrics[metric])
                )

            long_df.at[
                row_index,
                f"delta_{metric}_from_previous"
            ] = previous_delta

        previous_prediction = row[
            "normalized_prediction"
        ]

        previous_correct = bool(row["correct"])

        previous_metrics = {
            metric: row[metric]
            for metric in METRICS
        }


# ============================================================
# FIRST FAILURE / RECOVERY INFORMATION
# ============================================================

long_df["first_failure_stage"] = pd.NA
long_df["first_corruption_failure_severity"] = pd.NA
long_df["ever_failed_under_corruption"] = False
long_df["ever_recovered_after_failure"] = False
long_df["final_severe_correct"] = False


for _, idx in long_df.groupby(
    ["image_id", "question_id"]
).groups.items():

    idx = list(idx)

    group = (
        long_df.loc[idx]
        .sort_values("stage_index")
    )

    clean_correct = bool(
        group.iloc[0]["correct"]
    )

    corrupted = group[
        group["stage"] != "clean"
    ]

    if not clean_correct:
        first_failure_stage = "clean"
        first_corruption_failure = "already_incorrect_clean"

    else:
        failures = corrupted[
            corrupted["correct"] == False
        ]

        if len(failures) == 0:
            first_failure_stage = "none"
            first_corruption_failure = "none"
        else:
            first_failure_stage = failures.iloc[0]["stage"]
            first_corruption_failure = failures.iloc[0]["severity"]

    ever_failed_under_corruption = bool(
        (~corrupted["correct"]).any()
    )

    failure_seen = False
    recovery_seen = False

    for _, row in corrupted.iterrows():
        if not bool(row["correct"]):
            failure_seen = True
        elif failure_seen and bool(row["correct"]):
            recovery_seen = True

    severe_correct = bool(
        group.loc[
            group["stage"] == "severe",
            "correct"
        ].iloc[0]
    )

    for row_index in group.index:

        long_df.at[
            row_index,
            "first_failure_stage"
        ] = first_failure_stage

        long_df.at[
            row_index,
            "first_corruption_failure_severity"
        ] = first_corruption_failure

        long_df.at[
            row_index,
            "ever_failed_under_corruption"
        ] = ever_failed_under_corruption

        long_df.at[
            row_index,
            "ever_recovered_after_failure"
        ] = recovery_seen

        long_df.at[
            row_index,
            "final_severe_correct"
        ] = severe_correct


# ============================================================
# CREATE WIDE TABLE
# ============================================================

wide_rows = []

for (image_id, question_id), group in long_df.groupby(
    ["image_id", "question_id"]
):

    group = group.sort_values("stage_index")

    first = group.iloc[0]

    row = {
        "image_id": image_id,
        "question_id": question_id,
        "question": first["question"],
        "ground_truth": first["ground_truth"],
        "normalized_ground_truth":
            first["normalized_ground_truth"],
        "first_failure_stage":
            first["first_failure_stage"],
        "first_corruption_failure_severity":
            first["first_corruption_failure_severity"],
        "ever_failed_under_corruption":
            first["ever_failed_under_corruption"],
        "ever_recovered_after_failure":
            first["ever_recovered_after_failure"],
        "final_severe_correct":
            first["final_severe_correct"],
    }

    for _, stage in group.iterrows():

        condition = stage["stage"]

        row[f"{condition}_generated_answer"] = (
            stage["generated_answer"]
        )

        row[f"{condition}_normalized_prediction"] = (
            stage["normalized_prediction"]
        )

        row[f"{condition}_correct"] = (
            stage["correct"]
        )

        row[f"{condition}_noise_mean"] = (
            stage["noise_mean"]
        )

        row[f"{condition}_noise_std"] = (
            stage["noise_std"]
        )

        row[f"{condition}_noise_seed"] = (
            stage["noise_seed"]
        )

        row[f"{condition}_answer_changed_from_clean"] = (
            stage["answer_changed_from_clean"]
        )

        row[f"{condition}_answer_changed_from_previous"] = (
            stage["answer_changed_from_previous"]
        )

        row[f"{condition}_correctness_transition"] = (
            stage["correctness_transition"]
        )

        row[
            f"{condition}_num_non_special_answer_tokens"
        ] = stage["num_non_special_answer_tokens"]

        for metric in METRICS:

            row[f"{condition}_{metric}"] = (
                stage[metric]
            )

            row[
                f"{condition}_delta_{metric}_from_clean"
            ] = stage[
                f"delta_{metric}_from_clean"
            ]

            row[
                f"{condition}_delta_{metric}_from_previous"
            ] = stage[
                f"delta_{metric}_from_previous"
            ]

    wide_rows.append(row)


wide_df = pd.DataFrame(wide_rows)


# ============================================================
# FINAL VALIDATION
# ============================================================

metric_values_finite = bool(
    np.isfinite(
        long_df[METRICS]
        .astype(float)
        .to_numpy()
    ).all()
)

clean_correct_count = int(
    long_df.loc[
        long_df["stage"] == "clean",
        "correct"
    ].sum()
)

clean_incorrect_count = 20 - clean_correct_count

validation = {
    "long_rows": int(len(long_df)),
    "wide_rows": int(len(wide_df)),
    "unique_samples": int(
        long_df[
            ["image_id", "question_id"]
        ].drop_duplicates().shape[0]
    ),
    "stage_counts": {
        k: int(v)
        for k, v in stage_counts.items()
    },
    "duplicate_rows": duplicate_count,
    "missing_stage_samples": int(
        (trajectory_counts != 4).sum()
    ),
    "all_uncertainty_metrics_finite":
        metric_values_finite,
    "clean_correct": clean_correct_count,
    "clean_incorrect": clean_incorrect_count,
    "expected_clean_correct": 17,
    "expected_clean_incorrect": 3,
    "clean_baseline_matches_expected":
        clean_correct_count == 17
        and clean_incorrect_count == 3,
    "expected_noise_std": EXPECTED_NOISE_STD,
}


if not metric_values_finite:
    raise ValueError(
        "STOP: NaN or Inf found in uncertainty metrics"
    )

if clean_correct_count != 17 or clean_incorrect_count != 3:
    raise ValueError(
        "STOP: Clean baseline does not match frozen 17/3 result"
    )

if len(wide_df) != 20:
    raise ValueError(
        f"STOP: Expected 20 wide rows, found {len(wide_df)}"
    )


# ============================================================
# SAVE
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

long_df.to_csv(
    LONG_OUTPUT,
    index=False,
)

wide_df.to_csv(
    WIDE_OUTPUT,
    index=False,
)

with open(
    VALIDATION_OUTPUT,
    "w"
) as f:
    json.dump(
        validation,
        f,
        indent=2,
    )


# ============================================================
# REPORT
# ============================================================

print("\n==========================================")
print("GAUSSIAN NOISE ANALYSIS CHECKPOINT")
print("==========================================")

for stage in STAGE_ORDER:

    subset = long_df[
        long_df["stage"] == stage
    ]

    correct = int(subset["correct"].sum())
    incorrect = len(subset) - correct

    print(
        f"{stage.upper():7s}: "
        f"{correct} correct / {incorrect} incorrect"
    )


print("\nFirst failure stage:")
print(
    wide_df[
        "first_failure_stage"
    ].value_counts(
        dropna=False
    )
)


print("\nValidation:")
print("Long rows:", len(long_df))
print("Wide rows:", len(wide_df))

print(
    "Unique samples:",
    long_df[
        ["image_id", "question_id"]
    ].drop_duplicates().shape[0]
)

print(
    "Duplicates:",
    duplicate_count
)

print(
    "Missing conditions:",
    int((trajectory_counts != 4).sum())
)

print(
    "All uncertainty metrics finite:",
    metric_values_finite
)

print(
    "Clean baseline:",
    clean_correct_count,
    "correct /",
    clean_incorrect_count,
    "incorrect"
)


print("\nCreated:")
print(LONG_OUTPUT)
print(WIDE_OUTPUT)
print(VALIDATION_OUTPUT)

print("\nALL HARD VALIDATION GATES PASSED.")
print("Do not commit or push yet.")

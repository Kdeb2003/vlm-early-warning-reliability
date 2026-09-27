from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# FILES
# ============================================================

INPUT_FILE = Path(
    "results/noise_analysis/trajectory_wide.csv"
)

OUTPUT_DIR = Path(
    "results/noise_analysis/failure_groups"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    INPUT_FILE,
    dtype={
        "image_id": str,
        "question_id": str,
    }
)


# ============================================================
# USE ONLY SAMPLES THAT WERE CORRECT AT CLEAN
# ============================================================

clean_correct_df = df[
    df["clean_correct"] == True
].copy()

if len(clean_correct_df) != 17:
    raise ValueError(
        f"Expected 17 clean-correct samples, "
        f"found {len(clean_correct_df)}"
    )


# ============================================================
# IMPORTANT UNCERTAINTY SIGNALS
# ============================================================

METRICS = [
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
]


# ============================================================
# GENERAL SAMPLE INFORMATION
# ============================================================

selected_columns = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "normalized_ground_truth",

    "first_failure_stage",
    "first_corruption_failure_severity",

    "ever_failed_under_corruption",
    "ever_recovered_after_failure",
    "final_severe_correct",
]


# ============================================================
# CLEAN STAGE
# ============================================================

selected_columns += [
    "clean_generated_answer",
    "clean_normalized_prediction",
    "clean_correct",
    "clean_correctness_transition",
    "clean_num_non_special_answer_tokens",
]

for metric in METRICS:
    selected_columns.append(
        f"clean_{metric}"
    )


# ============================================================
# MILD / MEDIUM / SEVERE
# ============================================================

for stage in [
    "mild",
    "medium",
    "severe",
]:

    selected_columns += [
        f"{stage}_generated_answer",
        f"{stage}_normalized_prediction",

        f"{stage}_correct",

        f"{stage}_noise_std",
        f"{stage}_noise_seed",

        f"{stage}_answer_changed_from_clean",
        f"{stage}_answer_changed_from_previous",

        f"{stage}_correctness_transition",

        f"{stage}_num_non_special_answer_tokens",
    ]

    for metric in METRICS:

        selected_columns += [
            f"{stage}_{metric}",

            f"{stage}_delta_{metric}_from_clean",

            f"{stage}_delta_{metric}_from_previous",
        ]


# ============================================================
# VERIFY THAT ALL COLUMNS EXIST
# ============================================================

missing = [
    column
    for column in selected_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        "These expected columns are missing:\n"
        + "\n".join(missing)
    )


# ============================================================
# SPLIT THE 17 CLEAN-CORRECT SAMPLES
# ============================================================

mild_df = clean_correct_df[
    clean_correct_df["first_failure_stage"]
    == "mild"
][selected_columns].copy()


medium_df = clean_correct_df[
    clean_correct_df["first_failure_stage"]
    == "medium"
][selected_columns].copy()


severe_df = clean_correct_df[
    clean_correct_df["first_failure_stage"]
    == "severe"
][selected_columns].copy()


never_df = clean_correct_df[
    clean_correct_df["first_failure_stage"]
    == "none"
][selected_columns].copy()


# ============================================================
# MEDIUM SPECIAL CASE
# ============================================================
#
# There is currently NO sample whose first failure occurs
# at Medium.
#
# We must NOT invent probability / entropy / NLL values.
#
# Instead, if the group is empty, create one clearly marked
# informational row. Fixed experiment information such as
# noise levels can still be shown.
# ============================================================

if len(medium_df) == 0:

    placeholder = {
        column: pd.NA
        for column in selected_columns
    }

    placeholder["image_id"] = "NO_SAMPLE"
    placeholder["question_id"] = "NO_SAMPLE"

    placeholder["question"] = (
        "No clean-correct sample first failed "
        "at medium Gaussian noise."
    )

    placeholder["ground_truth"] = pd.NA
    placeholder["normalized_ground_truth"] = pd.NA

    placeholder["first_failure_stage"] = "medium"
    placeholder[
        "first_corruption_failure_severity"
    ] = "NO_SAMPLE"

    placeholder[
        "ever_failed_under_corruption"
    ] = False

    placeholder[
        "ever_recovered_after_failure"
    ] = False

    placeholder[
        "final_severe_correct"
    ] = pd.NA


    # --------------------------------------------
    # Fixed experiment information
    # --------------------------------------------

    placeholder["mild_noise_std"] = 10
    placeholder["medium_noise_std"] = 25
    placeholder["severe_noise_std"] = 50


    # --------------------------------------------
    # Correctness / answers cannot be assigned
    # because no actual sample exists.
    # --------------------------------------------

    placeholder["clean_correct"] = pd.NA
    placeholder["mild_correct"] = pd.NA
    placeholder["medium_correct"] = pd.NA
    placeholder["severe_correct"] = pd.NA

    placeholder[
        "clean_correctness_transition"
    ] = "NO_SAMPLE"

    placeholder[
        "mild_correctness_transition"
    ] = "NO_SAMPLE"

    placeholder[
        "medium_correctness_transition"
    ] = "NO_SAMPLE"

    placeholder[
        "severe_correctness_transition"
    ] = "NO_SAMPLE"


    medium_df = pd.DataFrame(
        [placeholder],
        columns=selected_columns
    )


# ============================================================
# SAVE FILES
# ============================================================

mild_df.to_csv(
    OUTPUT_DIR / "first_fail_mild.csv",
    index=False
)

medium_df.to_csv(
    OUTPUT_DIR / "first_fail_medium.csv",
    index=False
)

severe_df.to_csv(
    OUTPUT_DIR / "first_fail_severe.csv",
    index=False
)

never_df.to_csv(
    OUTPUT_DIR / "never_fail.csv",
    index=False
)


# ============================================================
# GROUP SUMMARY
# ============================================================

actual_medium_count = len(
    clean_correct_df[
        clean_correct_df["first_failure_stage"]
        == "medium"
    ]
)

summary = pd.DataFrame({
    "group": [
        "first_fail_mild",
        "first_fail_medium",
        "first_fail_severe",
        "never_fail",
    ],

    "sample_count": [
        len(mild_df),
        actual_medium_count,
        len(severe_df),
        len(never_df),
    ],

    "meaning": [
        "First becomes incorrect at mild noise",
        "No sample currently first fails at medium noise",
        "First becomes incorrect at severe noise",
        "Remains correct through all noise stages",
    ],
})

summary.to_csv(
    OUTPUT_DIR / "failure_group_counts.csv",
    index=False
)


# ============================================================
# VALIDATE REAL SAMPLE COUNTS
# ============================================================

real_total = (
    len(mild_df)
    + actual_medium_count
    + len(severe_df)
    + len(never_df)
)

if real_total != 17:
    raise ValueError(
        f"Expected 17 real clean-correct samples, "
        f"found {real_total}"
    )


# ============================================================
# PRINT RESULT
# ============================================================

print("\n========================================")
print("NOISE FAILURE GROUPS")
print("========================================")

print(
    "Clean-correct samples:",
    len(clean_correct_df)
)

print(
    "First fail at mild:",
    len(mild_df)
)

print(
    "First fail at medium:",
    actual_medium_count
)

print(
    "First fail at severe:",
    len(severe_df)
)

print(
    "Never fail:",
    len(never_df)
)

print("\nFiles created:")

print(
    OUTPUT_DIR / "first_fail_mild.csv"
)

print(
    OUTPUT_DIR / "first_fail_medium.csv"
)

print(
    OUTPUT_DIR / "first_fail_severe.csv"
)

print(
    OUTPUT_DIR / "never_fail.csv"
)

print(
    OUTPUT_DIR / "failure_group_counts.csv"
)

print("\nDONE.")
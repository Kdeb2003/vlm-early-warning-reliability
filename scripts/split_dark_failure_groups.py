from pathlib import Path
import json

import pandas as pd


# ============================================================
# PATHS
# ============================================================

INPUT_CSV = Path(
    "results/dark_analysis/trajectory_wide.csv"
)

VALIDATION_JSON = Path(
    "results/dark_analysis/validation_summary.json"
)

OUTPUT_DIR = Path(
    "results/dark_analysis/failure_groups"
)

FIRST_FAIL_MILD_OUTPUT = (
    OUTPUT_DIR / "first_fail_mild.csv"
)

FIRST_FAIL_MEDIUM_OUTPUT = (
    OUTPUT_DIR / "first_fail_medium.csv"
)

FIRST_FAIL_SEVERE_OUTPUT = (
    OUTPUT_DIR / "first_fail_severe.csv"
)

NEVER_FAIL_OUTPUT = (
    OUTPUT_DIR / "never_fail.csv"
)

ALREADY_INCORRECT_CLEAN_OUTPUT = (
    OUTPUT_DIR / "already_incorrect_clean.csv"
)

COUNTS_OUTPUT = (
    OUTPUT_DIR / "failure_group_counts.csv"
)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LOAD WIDE TRAJECTORY TABLE
# ============================================================

df = pd.read_csv(
    INPUT_CSV,
    dtype={
        "image_id": str,
        "question_id": str,
    },
)


# ============================================================
# BASIC VALIDATION
# ============================================================

if len(df) != 20:

    raise ValueError(
        "STOP: Expected exactly 20 samples in "
        "trajectory_wide.csv, "
        f"found {len(df)}"
    )


if (
    df[
        [
            "image_id",
            "question_id",
        ]
    ]
    .duplicated()
    .any()
):

    raise ValueError(
        "STOP: Duplicate samples found in "
        "trajectory_wide.csv"
    )


# ============================================================
# FIND FIRST-FAILURE COLUMN
# ============================================================

if "first_failure_stage" in df.columns:

    failure_column = "first_failure_stage"

elif "first_failure_severity" in df.columns:

    failure_column = "first_failure_severity"

else:

    raise ValueError(
        "STOP: Could not find "
        "'first_failure_stage' or "
        "'first_failure_severity' "
        "in trajectory_wide.csv"
    )


# ============================================================
# NORMALIZE FIRST-FAILURE LABELS
# ============================================================

failure_labels = (
    df[
        failure_column
    ]
    .fillna("none")
    .astype(str)
    .str.strip()
    .str.lower()
)


valid_labels = {
    "clean",
    "mild",
    "medium",
    "severe",
    "never",
    "none",
}


observed_labels = set(
    failure_labels.unique()
)


unexpected_labels = (
    observed_labels
    - valid_labels
)


if unexpected_labels:

    raise ValueError(
        "STOP: Unexpected first-failure labels: "
        f"{sorted(unexpected_labels)}"
    )


# ============================================================
# SPLIT FAILURE GROUPS
# ============================================================

first_fail_mild = df[
    failure_labels == "mild"
].copy()


first_fail_medium = df[
    failure_labels == "medium"
].copy()


first_fail_severe = df[
    failure_labels == "severe"
].copy()


never_fail = df[
    failure_labels.isin(
        [
            "never",
            "none",
        ]
    )
].copy()


already_incorrect_clean = df[
    failure_labels == "clean"
].copy()


# ============================================================
# DEFINE GROUPS
# ============================================================

groups = {

    "first_fail_mild":
        first_fail_mild,

    "first_fail_medium":
        first_fail_medium,

    "first_fail_severe":
        first_fail_severe,

    "never_fail":
        never_fail,

    "already_incorrect_clean":
        already_incorrect_clean,
}


# ============================================================
# VALIDATE NO SAMPLE APPEARS IN MULTIPLE GROUPS
# ============================================================

all_group_keys = []


for group_name, group_df in groups.items():

    group_keys = (
        group_df[
            "image_id"
        ].astype(str)
        + "_"
        + group_df[
            "question_id"
        ].astype(str)
    ).tolist()

    all_group_keys.extend(
        group_keys
    )


if len(
    all_group_keys
) != len(
    set(
        all_group_keys
    )
):

    raise ValueError(
        "STOP: At least one sample appears "
        "in more than one failure group"
    )


# ============================================================
# VALIDATE ALL 20 SAMPLES ACCOUNTED FOR
# ============================================================

total_grouped = sum(
    len(group_df)
    for group_df
    in groups.values()
)


if total_grouped != 20:

    raise ValueError(
        "STOP: Failure groups do not account "
        "for all 20 samples. "
        f"Grouped = {total_grouped}"
    )


# ============================================================
# OBSERVED COUNTS
# ============================================================

observed_counts = {

    "first_fail_mild":
        len(
            first_fail_mild
        ),

    "first_fail_medium":
        len(
            first_fail_medium
        ),

    "first_fail_severe":
        len(
            first_fail_severe
        ),

    "never_fail":
        len(
            never_fail
        ),

    "already_incorrect_clean":
        len(
            already_incorrect_clean
        ),
}


# ============================================================
# OPTIONAL CROSS-CHECK AGAINST VALIDATION SUMMARY
# ============================================================

validation_counts_match = None


if VALIDATION_JSON.exists():

    with open(
        VALIDATION_JSON,
        "r",
        encoding="utf-8",
    ) as file:

        validation = json.load(
            file
        )


    source_counts = (
        validation.get(
            "first_failure_stage_counts"
        )
        or
        validation.get(
            "first_failure_severity_counts"
        )
    )


    if source_counts is not None:

        expected_counts = {

            "first_fail_mild":
                int(
                    source_counts.get(
                        "mild",
                        0,
                    )
                ),

            "first_fail_medium":
                int(
                    source_counts.get(
                        "medium",
                        0,
                    )
                ),

            "first_fail_severe":
                int(
                    source_counts.get(
                        "severe",
                        0,
                    )
                ),

            "never_fail":
                int(
                    source_counts.get(
                        "never",
                        source_counts.get(
                            "none",
                            0,
                        ),
                    )
                ),

            "already_incorrect_clean":
                int(
                    source_counts.get(
                        "clean",
                        0,
                    )
                ),
        }


        validation_counts_match = (
            observed_counts
            == expected_counts
        )


        if not validation_counts_match:

            raise ValueError(
                "STOP: Darkness failure-group counts "
                "do not match validation_summary.json.\n"
                f"Expected: {expected_counts}\n"
                f"Observed: {observed_counts}"
            )


# ============================================================
# SAVE GROUP FILES
# ============================================================

first_fail_mild.to_csv(
    FIRST_FAIL_MILD_OUTPUT,
    index=False,
)


first_fail_medium.to_csv(
    FIRST_FAIL_MEDIUM_OUTPUT,
    index=False,
)


first_fail_severe.to_csv(
    FIRST_FAIL_SEVERE_OUTPUT,
    index=False,
)


never_fail.to_csv(
    NEVER_FAIL_OUTPUT,
    index=False,
)


already_incorrect_clean.to_csv(
    ALREADY_INCORRECT_CLEAN_OUTPUT,
    index=False,
)


# ============================================================
# SAVE FAILURE-GROUP COUNTS
# ============================================================

counts_df = pd.DataFrame(
    [
        {
            "group":
                "first_fail_mild",

            "count":
                len(
                    first_fail_mild
                ),
        },

        {
            "group":
                "first_fail_medium",

            "count":
                len(
                    first_fail_medium
                ),
        },

        {
            "group":
                "first_fail_severe",

            "count":
                len(
                    first_fail_severe
                ),
        },

        {
            "group":
                "never_fail",

            "count":
                len(
                    never_fail
                ),
        },

        {
            "group":
                "already_incorrect_clean",

            "count":
                len(
                    already_incorrect_clean
                ),
        },
    ]
)


counts_df.to_csv(
    COUNTS_OUTPUT,
    index=False,
)


# ============================================================
# FINAL REPORT
# ============================================================

print(
    "\n=========================================="
)

print(
    "DARKNESS FAILURE GROUP SPLIT"
)

print(
    "=========================================="
)


print(
    "\nFirst failure groups:"
)


print(
    "Mild   :",
    len(
        first_fail_mild
    ),
)


print(
    "Medium :",
    len(
        first_fail_medium
    ),
)


print(
    "Severe :",
    len(
        first_fail_severe
    ),
)


print(
    "Never  :",
    len(
        never_fail
    ),
)


print(
    "Clean already incorrect:",
    len(
        already_incorrect_clean
    ),
)


print(
    "\nTotal samples:",
    total_grouped,
)


if validation_counts_match is not None:

    print(
        "Validation-summary counts match:",
        validation_counts_match,
    )


print(
    "\nCreated:"
)


print(
    FIRST_FAIL_MILD_OUTPUT
)

print(
    FIRST_FAIL_MEDIUM_OUTPUT
)

print(
    FIRST_FAIL_SEVERE_OUTPUT
)

print(
    NEVER_FAIL_OUTPUT
)

print(
    ALREADY_INCORRECT_CLEAN_OUTPUT
)

print(
    COUNTS_OUTPUT
)


print(
    "\nALL DARKNESS FAILURE-GROUP "
    "VALIDATION PASSED."
)
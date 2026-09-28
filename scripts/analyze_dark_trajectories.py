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

DARK_SUMMARY = Path("results/dark_pilot/summary.csv")
DARK_MANIFEST = Path("data/pilot/dark_manifest.csv")
DARK_JSON_ROOT = Path("results/dark_pilot")

OUTPUT_DIR = Path("results/dark_analysis")

LONG_OUTPUT = OUTPUT_DIR / "trajectory_long.csv"
WIDE_OUTPUT = OUTPUT_DIR / "trajectory_wide.csv"
VALIDATION_OUTPUT = OUTPUT_DIR / "validation_summary.json"


# ============================================================
# FROZEN SETTINGS
# ============================================================

CONDITIONS = [
    "clean",
    "mild",
    "medium",
    "severe",
]

SEVERITY_RANK = {
    "clean": 0,
    "mild": 1,
    "medium": 2,
    "severe": 3,
}

BRIGHTNESS_FACTOR = {
    "clean": 1.00,
    "mild": 0.75,
    "medium": 0.50,
    "severe": 0.25,
}

CONTINUOUS_METRICS = [
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
]

ALL_METRICS = CONTINUOUS_METRICS + [
    "num_non_special_answer_tokens",
]


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_answer(value):
    """
    Frozen answer normalization:

    1. lowercase
    2. strip leading/trailing whitespace
    3. remove punctuation
    4. collapse internal whitespace
    5. exact normalized-string comparison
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

def make_sample_key(df):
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
    Numeric values:
    compare with floating-point tolerance.

    Everything else:
    compare as strings.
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


def correctness_transition(previous_correct, current_correct):
    """
    Return transition label between two consecutive stages.
    """

    previous_correct = bool(previous_correct)
    current_correct = bool(current_correct)

    if previous_correct and current_correct:
        return "stable_correct"

    if previous_correct and not current_correct:
        return "failure"

    if not previous_correct and current_correct:
        return "recovery"

    return "stable_incorrect"


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LOAD DATA
# ============================================================

clean = pd.read_csv(
    CLEAN_CSV,
    dtype={
        "image_id": str,
        "question_id": str,
    },
)

dark = pd.read_csv(
    DARK_SUMMARY,
    dtype={
        "image_id": str,
        "question_id": str,
    },
)

manifest = pd.read_csv(
    DARK_MANIFEST,
    dtype={
        "image_id": str,
        "question_id": str,
    },
)


# ============================================================
# REQUIRED SOURCE COLUMNS
# ============================================================

clean_required_columns = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "generated_answer",
] + ALL_METRICS


dark_required_columns = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "corruption",
    "severity",
    "brightness_factor",
    "generated_answer",
] + ALL_METRICS


manifest_required_columns = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "severity",
    "brightness_factor",
]


for column in clean_required_columns:

    if column not in clean.columns:

        raise ValueError(
            f"STOP: Missing clean column: {column}"
        )


for column in dark_required_columns:

    if column not in dark.columns:

        raise ValueError(
            f"STOP: Missing darkness summary column: {column}"
        )


for column in manifest_required_columns:

    if column not in manifest.columns:

        raise ValueError(
            f"STOP: Missing darkness manifest column: {column}"
        )


# ============================================================
# BASIC SOURCE VALIDATION
# ============================================================

if len(clean) != 20:

    raise ValueError(
        f"STOP: Expected 20 clean samples, "
        f"found {len(clean)}"
    )


if len(dark) != 60:

    raise ValueError(
        f"STOP: Expected 60 darkness rows, "
        f"found {len(dark)}"
    )


if len(manifest) != 60:

    raise ValueError(
        f"STOP: Expected 60 darkness manifest rows, "
        f"found {len(manifest)}"
    )


# ============================================================
# VALIDATE CORRUPTION LABEL
# ============================================================

corruption_labels = set(
    dark["corruption"]
    .astype(str)
    .unique()
)

if corruption_labels != {"brightness_reduction"}:

    raise ValueError(
        "STOP: Unexpected corruption label(s): "
        f"{corruption_labels}"
    )


# ============================================================
# VALIDATE DARKNESS SEVERITIES
# ============================================================

expected_dark_severities = {
    "mild",
    "medium",
    "severe",
}

actual_dark_severities = set(
    dark["severity"]
    .astype(str)
    .unique()
)

if actual_dark_severities != expected_dark_severities:

    raise ValueError(
        "STOP: Darkness severity mismatch. "
        f"Expected {expected_dark_severities}, "
        f"found {actual_dark_severities}"
    )


# ============================================================
# VALIDATE BRIGHTNESS FACTORS
# ============================================================

for severity in [
    "mild",
    "medium",
    "severe",
]:

    expected_factor = BRIGHTNESS_FACTOR[severity]

    subset = dark[
        dark["severity"] == severity
    ]

    factors = subset[
        "brightness_factor"
    ].astype(float)

    if not np.allclose(
        factors,
        expected_factor,
        rtol=0,
        atol=1e-12,
    ):

        raise ValueError(
            "STOP: Incorrect brightness factor for "
            f"{severity}. Expected {expected_factor}"
        )


brightness_factors_valid = True


# ============================================================
# PREPARE CLEAN ROWS
# ============================================================

clean_long = clean.copy()

clean_long["corruption_family"] = "darkness"
clean_long["corruption"] = "clean"

clean_long["condition"] = "clean"
clean_long["stage"] = "clean"

clean_long["severity"] = "clean"

clean_long["severity_rank"] = 0
clean_long["stage_index"] = 0

clean_long["brightness_factor"] = 1.00

clean_long["normalized_ground_truth"] = (
    clean_long[
        "ground_truth"
    ].apply(normalize_answer)
)

clean_long["normalized_prediction"] = (
    clean_long[
        "generated_answer"
    ].apply(normalize_answer)
)

clean_long["correct"] = (
    clean_long["normalized_ground_truth"]
    ==
    clean_long["normalized_prediction"]
)


# ============================================================
# HARD GATE:
# CLEAN BASELINE MUST BE 17 CORRECT / 3 INCORRECT
# ============================================================

clean_correct = int(
    clean_long["correct"].sum()
)

clean_incorrect = int(
    (~clean_long["correct"]).sum()
)

if (
    clean_correct != 17
    or clean_incorrect != 3
):

    raise ValueError(
        "STOP: Clean correctness mismatch. "
        "Expected 17 correct / 3 incorrect, "
        f"found {clean_correct} / {clean_incorrect}"
    )


# ============================================================
# PREPARE DARKNESS ROWS
# ============================================================

dark_long = dark.copy()

dark_long["corruption_family"] = "darkness"

dark_long["condition"] = (
    dark_long["severity"]
)

dark_long["stage"] = (
    dark_long["severity"]
)

dark_long["severity_rank"] = (
    dark_long["condition"]
    .map(SEVERITY_RANK)
)

dark_long["stage_index"] = (
    dark_long["severity_rank"]
)

if dark_long[
    "severity_rank"
].isna().any():

    bad_values = dark_long.loc[
        dark_long[
            "severity_rank"
        ].isna(),
        "condition",
    ].unique()

    raise ValueError(
        "STOP: Unknown darkness severity values: "
        f"{bad_values}"
    )


dark_long["normalized_ground_truth"] = (
    dark_long[
        "ground_truth"
    ].apply(normalize_answer)
)

dark_long["normalized_prediction"] = (
    dark_long[
        "generated_answer"
    ].apply(normalize_answer)
)

dark_long["correct"] = (
    dark_long[
        "normalized_ground_truth"
    ]
    ==
    dark_long[
        "normalized_prediction"
    ]
)


# ============================================================
# VALIDATE SUMMARY AGAINST DARK MANIFEST
# ============================================================

manifest_check = dark_long.merge(
    manifest[
        [
            "image_id",
            "question_id",
            "question",
            "ground_truth",
            "severity",
            "brightness_factor",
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
    suffixes=(
        "_result",
        "_manifest",
    ),
    how="outer",
    indicator=True,
)


if not (
    manifest_check["_merge"] == "both"
).all():

    raise ValueError(
        "STOP: Darkness summary does not align "
        "completely with dark_manifest.csv"
    )


for field in [
    "question",
    "ground_truth",
    "brightness_factor",
]:

    left = f"{field}_result"
    right = f"{field}_manifest"

    if field == "brightness_factor":

        mismatch = ~np.isclose(
            manifest_check[
                left
            ].astype(float),
            manifest_check[
                right
            ].astype(float),
            rtol=0,
            atol=1e-12,
        )

    else:

        mismatch = (
            manifest_check[
                left
            ].astype(str)
            !=
            manifest_check[
                right
            ].astype(str)
        )

    if mismatch.any():

        raise ValueError(
            "STOP: Darkness manifest mismatch "
            f"detected for {field}"
        )


manifest_alignment_valid = True


# ============================================================
# VALIDATE ALL 60 DARKNESS ROWS AGAINST JSON FILES
# ============================================================

dark_json_match_count = 0


FIELDS_TO_CHECK = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "severity",
    "brightness_factor",
    "generated_answer",
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
    "num_non_special_answer_tokens",
]


for _, row in dark.iterrows():

    severity = str(
        row["severity"]
    )

    json_path = (
        DARK_JSON_ROOT
        / severity
        / (
            f"{row['image_id']}_"
            f"{row['question_id']}.json"
        )
    )

    if not json_path.exists():

        raise ValueError(
            "STOP: Missing darkness JSON file: "
            f"{json_path}"
        )


    data = load_json(
        json_path
    )


    for field in FIELDS_TO_CHECK:

        if field not in data:

            raise ValueError(
                f"STOP: {field} missing "
                f"in {json_path}"
            )

        if not values_match(
            row[field],
            data[field],
        ):

            raise ValueError(
                "STOP: JSON/summary mismatch\n"
                f"File: {json_path}\n"
                f"Field: {field}\n"
                f"CSV: {row[field]}\n"
                f"JSON: {data[field]}"
            )


    dark_json_match_count += 1


if dark_json_match_count != 60:

    raise ValueError(
        "STOP: Expected 60 darkness JSON matches, "
        f"found {dark_json_match_count}"
    )


# ============================================================
# CLEAN / CORRUPTION SAMPLE ALIGNMENT
# ============================================================

clean_keys = set(
    make_sample_key(
        clean_long
    )
)

dark_keys = set(
    make_sample_key(
        dark_long
    )
)

if clean_keys != dark_keys:

    only_clean = sorted(
        clean_keys - dark_keys
    )

    only_dark = sorted(
        dark_keys - clean_keys
    )

    raise ValueError(
        "STOP: Clean and darkness sample IDs "
        "do not align.\n"
        f"Only clean: {only_clean}\n"
        f"Only darkness: {only_dark}"
    )


clean_dark_sample_alignment = True


# ============================================================
# BUILD LONG TABLE
# ============================================================

required_columns = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",

    "corruption_family",
    "corruption",

    "condition",
    "stage",
    "severity",
    "severity_rank",
    "stage_index",

    "brightness_factor",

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
        clean_long[
            required_columns
        ],
        dark_long[
            required_columns
        ],
    ],
    ignore_index=True,
)


trajectory_long = trajectory_long.sort_values(
    by=[
        "image_id",
        "question_id",
        "severity_rank",
    ]
).reset_index(
    drop=True
)


trajectory_long[
    "sample_key"
] = make_sample_key(
    trajectory_long
)


# ============================================================
# LONG-TABLE BASIC VALIDATION
# ============================================================

if len(
    trajectory_long
) != 80:

    raise ValueError(
        "STOP: Long table should contain "
        f"80 rows, found {len(trajectory_long)}"
    )


condition_counts = (
    trajectory_long[
        "condition"
    ]
    .value_counts()
    .to_dict()
)


for condition in CONDITIONS:

    if (
        condition_counts.get(
            condition,
            0,
        )
        != 20
    ):

        raise ValueError(
            "STOP: Expected 20 "
            f"{condition} rows, found "
            f"{condition_counts.get(condition, 0)}"
        )


unique_samples = (
    trajectory_long[
        "sample_key"
    ].nunique()
)


if unique_samples != 20:

    raise ValueError(
        "STOP: Expected 20 unique samples, "
        f"found {unique_samples}"
    )


sample_counts = (
    trajectory_long
    .groupby(
        "sample_key"
    )
    .size()
)


if not (
    sample_counts == 4
).all():

    raise ValueError(
        "STOP: Every sample must appear "
        "exactly four times"
    )


duplicate_count = int(
    trajectory_long
    .duplicated(
        subset=[
            "image_id",
            "question_id",
            "condition",
        ]
    )
    .sum()
)


if duplicate_count != 0:

    raise ValueError(
        "STOP: Found "
        f"{duplicate_count} duplicate "
        "sample-condition rows"
    )


expected_conditions = set(
    CONDITIONS
)

missing_condition_count = 0


for _, group in (
    trajectory_long
    .groupby(
        "sample_key"
    )
):

    actual_conditions = set(
        group["condition"]
    )

    missing_condition_count += len(
        expected_conditions
        - actual_conditions
    )


if missing_condition_count != 0:

    raise ValueError(
        "STOP: Missing condition count = "
        f"{missing_condition_count}"
    )


# ============================================================
# QUESTION / GROUND-TRUTH CONSISTENCY
# ============================================================

question_ground_truth_mismatch_count = 0


for _, group in (
    trajectory_long
    .groupby(
        "sample_key"
    )
):

    if (
        group[
            "question"
        ].astype(str).nunique()
        != 1
    ):

        question_ground_truth_mismatch_count += 1

    if (
        group[
            "ground_truth"
        ].astype(str).nunique()
        != 1
    ):

        question_ground_truth_mismatch_count += 1


if (
    question_ground_truth_mismatch_count
    != 0
):

    raise ValueError(
        "STOP: Question/ground-truth "
        "inconsistency detected across stages. "
        f"Count = "
        f"{question_ground_truth_mismatch_count}"
    )


question_ground_truth_consistent = True


# ============================================================
# NUMERIC VALIDATION
# ============================================================

nan_inf_count = 0


for metric in ALL_METRICS:

    values = pd.to_numeric(
        trajectory_long[
            metric
        ],
        errors="coerce",
    )

    invalid = (
        values.isna()
        |
        ~np.isfinite(
            values
        )
    )

    nan_inf_count += int(
        invalid.sum()
    )


if nan_inf_count != 0:

    raise ValueError(
        "STOP: Found "
        f"{nan_inf_count} NaN/Inf "
        "metric values"
    )


# ============================================================
# REPRODUCE CLEAN METRICS
# ============================================================

reconstructed_clean = (
    trajectory_long[
        trajectory_long[
            "condition"
        ] == "clean"
    ]
    .sort_values(
        [
            "image_id",
            "question_id",
        ]
    )
    .reset_index(
        drop=True
    )
)


original_clean = (
    clean
    .sort_values(
        [
            "image_id",
            "question_id",
        ]
    )
    .reset_index(
        drop=True
    )
)


for metric in ALL_METRICS:

    if not np.allclose(
        reconstructed_clean[
            metric
        ].astype(float),
        original_clean[
            metric
        ].astype(float),
        rtol=1e-9,
        atol=1e-12,
    ):

        raise ValueError(
            "STOP: Clean metric reproduction "
            f"failed for {metric}"
        )


clean_metrics_match = True


# ============================================================
# ADD LONG-TABLE TRAJECTORY FIELDS
# ============================================================

trajectory_long[
    "answer_changed_from_clean"
] = False

trajectory_long[
    "answer_changed_from_previous"
] = False

trajectory_long[
    "correctness_transition_from_previous"
] = ""


for metric in CONTINUOUS_METRICS:

    trajectory_long[
        f"delta_{metric}_from_clean"
    ] = 0.0

    trajectory_long[
        f"delta_{metric}_from_previous"
    ] = 0.0


for sample_key_value, group in (
    trajectory_long
    .groupby(
        "sample_key",
        sort=False,
    )
):

    group = group.sort_values(
        "severity_rank"
    )

    indices = list(
        group.index
    )

    clean_idx = indices[0]

    clean_prediction = (
        trajectory_long.loc[
            clean_idx,
            "normalized_prediction",
        ]
    )


    clean_metric_values = {
        metric: float(
            trajectory_long.loc[
                clean_idx,
                metric,
            ]
        )
        for metric in CONTINUOUS_METRICS
    }


    for position, idx in enumerate(
        indices
    ):

        current_prediction = (
            trajectory_long.loc[
                idx,
                "normalized_prediction",
            ]
        )


        if position == 0:

            trajectory_long.loc[
                idx,
                "answer_changed_from_clean",
            ] = False

            trajectory_long.loc[
                idx,
                "answer_changed_from_previous",
            ] = False

            trajectory_long.loc[
                idx,
                "correctness_transition_from_previous",
            ] = "clean_baseline"


            for metric in CONTINUOUS_METRICS:

                trajectory_long.loc[
                    idx,
                    f"delta_{metric}_from_clean",
                ] = 0.0

                trajectory_long.loc[
                    idx,
                    f"delta_{metric}_from_previous",
                ] = 0.0


            continue


        previous_idx = (
            indices[
                position - 1
            ]
        )


        previous_prediction = (
            trajectory_long.loc[
                previous_idx,
                "normalized_prediction",
            ]
        )


        trajectory_long.loc[
            idx,
            "answer_changed_from_clean",
        ] = (
            current_prediction
            != clean_prediction
        )


        trajectory_long.loc[
            idx,
            "answer_changed_from_previous",
        ] = (
            current_prediction
            != previous_prediction
        )


        previous_correct = (
            trajectory_long.loc[
                previous_idx,
                "correct",
            ]
        )

        current_correct = (
            trajectory_long.loc[
                idx,
                "correct",
            ]
        )


        trajectory_long.loc[
            idx,
            "correctness_transition_from_previous",
        ] = correctness_transition(
            previous_correct,
            current_correct,
        )


        for metric in CONTINUOUS_METRICS:

            current_value = float(
                trajectory_long.loc[
                    idx,
                    metric,
                ]
            )

            previous_value = float(
                trajectory_long.loc[
                    previous_idx,
                    metric,
                ]
            )


            trajectory_long.loc[
                idx,
                f"delta_{metric}_from_clean",
            ] = (
                current_value
                -
                clean_metric_values[
                    metric
                ]
            )


            trajectory_long.loc[
                idx,
                f"delta_{metric}_from_previous",
            ] = (
                current_value
                -
                previous_value
            )


# ============================================================
# CREATE WIDE TABLE
# ============================================================

wide_rows = []


for sample_key_value, group in (
    trajectory_long
    .groupby(
        "sample_key"
    )
):

    group = group.sort_values(
        "severity_rank"
    )

    base = group.iloc[0]


    row = {
        "image_id":
            base["image_id"],

        "question_id":
            base["question_id"],

        "question":
            base["question"],

        "ground_truth":
            base["ground_truth"],

        "normalized_ground_truth":
            base[
                "normalized_ground_truth"
            ],
    }


    condition_data = {}


    for _, stage_row in (
        group.iterrows()
    ):

        condition = (
            stage_row[
                "condition"
            ]
        )

        condition_data[
            condition
        ] = stage_row


        row[
            f"{condition}_answer"
        ] = (
            stage_row[
                "generated_answer"
            ]
        )


        row[
            f"{condition}_normalized_prediction"
        ] = (
            stage_row[
                "normalized_prediction"
            ]
        )


        row[
            f"{condition}_correct"
        ] = bool(
            stage_row[
                "correct"
            ]
        )


        row[
            f"{condition}_brightness_factor"
        ] = float(
            stage_row[
                "brightness_factor"
            ]
        )


        row[
            f"{condition}_answer_changed_from_clean"
        ] = bool(
            stage_row[
                "answer_changed_from_clean"
            ]
        )


        row[
            f"{condition}_answer_changed_from_previous"
        ] = bool(
            stage_row[
                "answer_changed_from_previous"
            ]
        )


        row[
            f"{condition}_correctness_transition_from_previous"
        ] = (
            stage_row[
                "correctness_transition_from_previous"
            ]
        )


        for metric in ALL_METRICS:

            row[
                f"{condition}_{metric}"
            ] = (
                stage_row[
                    metric
                ]
            )


        for metric in CONTINUOUS_METRICS:

            row[
                f"{condition}_delta_{metric}_from_clean"
            ] = float(
                stage_row[
                    f"delta_{metric}_from_clean"
                ]
            )


            row[
                f"{condition}_delta_{metric}_from_previous"
            ] = float(
                stage_row[
                    f"delta_{metric}_from_previous"
                ]
            )


    # ========================================================
    # FIRST FAILURE
    # ========================================================

    clean_ok = bool(
        condition_data[
            "clean"
        ]["correct"]
    )

    mild_ok = bool(
        condition_data[
            "mild"
        ]["correct"]
    )

    medium_ok = bool(
        condition_data[
            "medium"
        ]["correct"]
    )

    severe_ok = bool(
        condition_data[
            "severe"
        ]["correct"]
    )


    if not clean_ok:

        first_failure_stage = "clean"

        first_corruption_failure_severity = (
            "already_incorrect_clean"
        )


    elif not mild_ok:

        first_failure_stage = "mild"

        first_corruption_failure_severity = (
            "mild"
        )


    elif not medium_ok:

        first_failure_stage = "medium"

        first_corruption_failure_severity = (
            "medium"
        )


    elif not severe_ok:

        first_failure_stage = "severe"

        first_corruption_failure_severity = (
            "severe"
        )


    else:

        first_failure_stage = "never"

        first_corruption_failure_severity = (
            "none"
        )


    row[
        "first_failure_stage"
    ] = first_failure_stage

    # Compatibility with older blur/noise analysis naming
    row[
        "first_failure_severity"
    ] = first_failure_stage

    row[
        "first_corruption_failure_severity"
    ] = (
        first_corruption_failure_severity
    )


    corrupted_correctness = [
        mild_ok,
        medium_ok,
        severe_ok,
    ]


    row[
        "ever_failed_under_corruption"
    ] = (
        not all(
            corrupted_correctness
        )
    )


    transitions = [
        condition_data[
            "mild"
        ][
            "correctness_transition_from_previous"
        ],

        condition_data[
            "medium"
        ][
            "correctness_transition_from_previous"
        ],

        condition_data[
            "severe"
        ][
            "correctness_transition_from_previous"
        ],
    ]


    row[
        "ever_recovered_after_failure"
    ] = (
        "recovery"
        in transitions
    )


    row[
        "final_severe_correct"
    ] = severe_ok


    wide_rows.append(
        row
    )


trajectory_wide = pd.DataFrame(
    wide_rows
)


trajectory_wide = (
    trajectory_wide
    .sort_values(
        [
            "image_id",
            "question_id",
        ]
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# WIDE TABLE VALIDATION
# ============================================================

if len(
    trajectory_wide
) != 20:

    raise ValueError(
        "STOP: Wide table should contain "
        f"20 rows, found {len(trajectory_wide)}"
    )


if (
    trajectory_wide[
        [
            "image_id",
            "question_id",
        ]
    ]
    .duplicated()
    .any()
):

    raise ValueError(
        "STOP: Duplicate samples found "
        "in wide table"
    )


# ============================================================
# DESCRIPTIVE COUNTS
# ============================================================

correctness_counts = {}


for condition in CONDITIONS:

    subset = trajectory_long[
        trajectory_long[
            "condition"
        ]
        == condition
    ]


    correct = int(
        subset[
            "correct"
        ].sum()
    )


    incorrect = int(
        (
            ~subset[
                "correct"
            ]
        ).sum()
    )


    correctness_counts[
        condition
    ] = {
        "correct":
            correct,

        "incorrect":
            incorrect,
    }


first_failure_counts = (
    trajectory_wide[
        "first_failure_stage"
    ]
    .value_counts()
    .reindex(
        [
            "clean",
            "mild",
            "medium",
            "severe",
            "never",
        ],
        fill_value=0,
    )
    .astype(int)
    .to_dict()
)


first_corruption_failure_counts = (
    trajectory_wide[
        "first_corruption_failure_severity"
    ]
    .value_counts()
    .to_dict()
)


recovery_sample_count = int(
    trajectory_wide[
        "ever_recovered_after_failure"
    ].sum()
)


# ============================================================
# SAVE OUTPUT FILES
# ============================================================

trajectory_long_output = (
    trajectory_long
    .drop(
        columns=[
            "sample_key"
        ]
    )
)


trajectory_long_output.to_csv(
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

    "analysis_family":
        "darkness_brightness_reduction",

    "brightness_factors": {
        key: float(value)
        for key, value
        in BRIGHTNESS_FACTOR.items()
    },

    "clean_correctness":
        correctness_counts[
            "clean"
        ],

    "mild_correctness":
        correctness_counts[
            "mild"
        ],

    "medium_correctness":
        correctness_counts[
            "medium"
        ],

    "severe_correctness":
        correctness_counts[
            "severe"
        ],

    "first_failure_stage_counts":
        first_failure_counts,

    "first_corruption_failure_counts":
        first_corruption_failure_counts,

    "recovery_sample_count":
        recovery_sample_count,

    "trajectory_long_row_count":
        int(
            len(
                trajectory_long
            )
        ),

    "trajectory_wide_row_count":
        int(
            len(
                trajectory_wide
            )
        ),

    "unique_samples":
        int(
            unique_samples
        ),

    "condition_counts": {
        key: int(value)
        for key, value
        in condition_counts.items()
    },

    "duplicate_sample_condition_count":
        int(
            duplicate_count
        ),

    "missing_sample_condition_count":
        int(
            missing_condition_count
        ),

    "question_ground_truth_mismatch_count":
        int(
            question_ground_truth_mismatch_count
        ),

    "nan_inf_metric_count":
        int(
            nan_inf_count
        ),

    "clean_metrics_match":
        bool(
            clean_metrics_match
        ),

    "clean_dark_sample_alignment":
        bool(
            clean_dark_sample_alignment
        ),

    "manifest_alignment_valid":
        bool(
            manifest_alignment_valid
        ),

    "brightness_factors_valid":
        bool(
            brightness_factors_valid
        ),

    "dark_rows_matching_summary_and_json":
        int(
            dark_json_match_count
        ),

    "dark_summary_json_match":
        bool(
            dark_json_match_count
            == 60
        ),

    "files_created": [
        str(
            LONG_OUTPUT
        ),
        str(
            WIDE_OUTPUT
        ),
        str(
            VALIDATION_OUTPUT
        ),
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

print(
    "\n=========================================="
)

print(
    "DARKNESS / BRIGHTNESS ANALYSIS CHECKPOINT"
)

print(
    "=========================================="
)


for condition in CONDITIONS:

    counts = correctness_counts[
        condition
    ]

    print(
        f"{condition.upper():7s}: "
        f"{counts['correct']} correct / "
        f"{counts['incorrect']} incorrect"
    )


print(
    "\nFirst failure stage:"
)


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


print(
    "\nValidation:"
)

print(
    "Long rows:",
    len(
        trajectory_long
    ),
)

print(
    "Wide rows:",
    len(
        trajectory_wide
    ),
)

print(
    "Unique samples:",
    unique_samples,
)

print(
    "Condition counts:",
    condition_counts,
)

print(
    "Duplicates:",
    duplicate_count,
)

print(
    "Missing conditions:",
    missing_condition_count,
)

print(
    "Question/GT mismatches:",
    question_ground_truth_mismatch_count,
)

print(
    "NaN/Inf metrics:",
    nan_inf_count,
)

print(
    "Clean metrics match:",
    clean_metrics_match,
)

print(
    "Clean/dark sample alignment:",
    clean_dark_sample_alignment,
)

print(
    "Manifest alignment:",
    manifest_alignment_valid,
)

print(
    "Brightness factors valid:",
    brightness_factors_valid,
)

print(
    "Dark JSON rows matched:",
    dark_json_match_count,
    "/ 60",
)

print(
    "Recovery samples:",
    recovery_sample_count,
)


print(
    "\nCreated:"
)

print(
    LONG_OUTPUT
)

print(
    WIDE_OUTPUT
)

print(
    VALIDATION_OUTPUT
)


print(
    "\nALL HARD VALIDATION GATES PASSED."
)

print(
    "Do not commit or push yet."
)
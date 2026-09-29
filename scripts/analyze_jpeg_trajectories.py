from pathlib import Path
import json
import re
import string

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

CLEAN_CSV = Path(
    "results/clean_analysis/uncertainty_metrics.csv"
)

JPEG_SUMMARY = Path(
    "results/jpeg_pilot/summary.csv"
)

JPEG_MANIFEST = Path(
    "data/pilot/jpeg_manifest.csv"
)

JPEG_JSON_ROOT = Path(
    "results/jpeg_pilot"
)

OUTPUT_DIR = Path(
    "results/jpeg_analysis"
)

LONG_OUTPUT = (
    OUTPUT_DIR / "trajectory_long.csv"
)

WIDE_OUTPUT = (
    OUTPUT_DIR / "trajectory_wide.csv"
)

VALIDATION_OUTPUT = (
    OUTPUT_DIR / "validation_summary.json"
)


# ============================================================
# FROZEN SETTINGS
# ============================================================

CONDITIONS = [
    "clean",
    "mild",
    "medium",
    "severe",
]

STAGE_INDEX = {
    "clean": 0,
    "mild": 1,
    "medium": 2,
    "severe": 3,
}

JPEG_QUALITY = {
    "mild": 70,
    "medium": 40,
    "severe": 15,
}

JPEG_SUBSAMPLING = 2
JPEG_OPTIMIZE = False
JPEG_PROGRESSIVE = False

EXPECTED_CORRECTNESS = {
    "clean": (17, 3),
    "mild": (17, 3),
    "medium": (16, 4),
    "severe": (16, 4),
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
# VALIDATED SMOKE ROW
# ============================================================

SMOKE_REFERENCE = {
    "image_id": "2353402",
    "question_id": "0121906",
    "severity": "mild",
    "jpeg_quality": 70,
    "ground_truth": "train",
    "generated_answer": "Train",
    "mean_generated_token_probability":
        0.7574405074119568,
    "min_generated_token_probability":
        0.7574405074119568,
    "mean_predictive_entropy":
        0.890906572341919,
    "max_predictive_entropy":
        0.890906572341919,
    "mean_token_nll":
        0.2778102827529126,
    "num_non_special_answer_tokens": 1,
}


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
        str.maketrans(
            "",
            "",
            string.punctuation,
        )
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def make_sample_key(df):
    return (
        df["image_id"].astype(str)
        + "_"
        + df["question_id"].astype(str)
    )


def load_json(path):
    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def parse_bool(value):
    """
    Safely convert boolean-like CSV / JSON values.

    Important:
    bool("False") is True in Python, so we do not use
    astype(bool) on string columns.
    """

    if isinstance(
        value,
        (bool, np.bool_),
    ):
        return bool(value)

    text = str(value).strip().lower()

    if text in {
        "true",
        "1",
        "yes",
    }:
        return True

    if text in {
        "false",
        "0",
        "no",
    }:
        return False

    raise ValueError(
        f"Cannot interpret boolean value: {value}"
    )


def numeric_match(
    first,
    second,
    atol=1e-9,
):
    return bool(
        np.isclose(
            float(first),
            float(second),
            rtol=1e-9,
            atol=atol,
        )
    )


def json_field_matches(
    csv_value,
    json_value,
    field,
):
    """
    Compare JSON and summary.csv values using the
    correct comparison for each field type.
    """

    boolean_fields = {
        "jpeg_optimize",
        "jpeg_progressive",
    }

    integer_fields = {
        "jpeg_quality",
        "jpeg_subsampling",
        "num_non_special_answer_tokens",
    }

    numeric_fields = set(
        CONTINUOUS_METRICS
    )

    # IDs and textual fields must match as strings.
    if field in {
        "image_id",
        "question_id",
        "question",
        "ground_truth",
        "severity",
        "generated_answer",
    }:
        return (
            str(csv_value)
            == str(json_value)
        )

    if field in boolean_fields:
        return (
            parse_bool(csv_value)
            == parse_bool(json_value)
        )

    if field in integer_fields:
        return (
            int(csv_value)
            == int(json_value)
        )

    if field in numeric_fields:
        return numeric_match(
            csv_value,
            json_value,
        )

    return (
        str(csv_value)
        == str(json_value)
    )


def correctness_transition(
    previous_correct,
    current_correct,
):
    previous_correct = bool(
        previous_correct
    )

    current_correct = bool(
        current_correct
    )

    if (
        previous_correct
        and current_correct
    ):
        return "stable_correct"

    if (
        previous_correct
        and not current_correct
    ):
        return "failure"

    if (
        not previous_correct
        and current_correct
    ):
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

jpeg = pd.read_csv(
    JPEG_SUMMARY,
    dtype={
        "image_id": str,
        "question_id": str,
    },
)

manifest = pd.read_csv(
    JPEG_MANIFEST,
    dtype={
        "image_id": str,
        "question_id": str,
    },
)


# ============================================================
# REQUIRED COLUMNS
# ============================================================

clean_required = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "generated_answer",
] + ALL_METRICS

jpeg_required = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "corruption",
    "severity",
    "jpeg_quality",
    "jpeg_subsampling",
    "jpeg_optimize",
    "jpeg_progressive",
    "generated_answer",
] + ALL_METRICS

manifest_required = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "severity",
    "jpeg_quality",
    "jpeg_subsampling",
    "jpeg_optimize",
    "jpeg_progressive",
]


for column in clean_required:
    if column not in clean.columns:
        raise ValueError(
            f"STOP: Missing clean column: {column}"
        )


for column in jpeg_required:
    if column not in jpeg.columns:
        raise ValueError(
            f"STOP: Missing JPEG summary column: {column}"
        )


for column in manifest_required:
    if column not in manifest.columns:
        raise ValueError(
            f"STOP: Missing JPEG manifest column: {column}"
        )


# ============================================================
# SOURCE ROW COUNTS
# ============================================================

if len(clean) != 20:
    raise ValueError(
        "STOP: Expected 20 clean rows, "
        f"found {len(clean)}"
    )


if len(jpeg) != 60:
    raise ValueError(
        "STOP: Expected 60 JPEG rows, "
        f"found {len(jpeg)}"
    )


if len(manifest) != 60:
    raise ValueError(
        "STOP: Expected 60 JPEG manifest rows, "
        f"found {len(manifest)}"
    )


# ============================================================
# CORRUPTION LABEL
# ============================================================

corruption_labels = set(
    jpeg["corruption"]
    .astype(str)
    .unique()
)

if corruption_labels != {
    "jpeg_recompression"
}:
    raise ValueError(
        "STOP: Unexpected JPEG corruption "
        f"label(s): {corruption_labels}"
    )


# ============================================================
# SEVERITY VALIDATION
# ============================================================

expected_severities = {
    "mild",
    "medium",
    "severe",
}

actual_severities = set(
    jpeg["severity"]
    .astype(str)
    .unique()
)

if (
    actual_severities
    != expected_severities
):
    raise ValueError(
        "STOP: JPEG severity mismatch. "
        f"Found {actual_severities}"
    )


source_stage_counts = (
    jpeg["severity"]
    .value_counts()
    .to_dict()
)

for severity in [
    "mild",
    "medium",
    "severe",
]:
    if (
        source_stage_counts.get(
            severity,
            0,
        )
        != 20
    ):
        raise ValueError(
            f"STOP: Expected 20 {severity} rows, "
            f"found "
            f"{source_stage_counts.get(severity, 0)}"
        )


# ============================================================
# JPEG QUALITY VALIDATION
# ============================================================

jpeg_quality_mismatch_count = 0

for severity in [
    "mild",
    "medium",
    "severe",
]:

    expected_quality = (
        JPEG_QUALITY[
            severity
        ]
    )

    subset = jpeg[
        jpeg["severity"]
        == severity
    ]

    mismatch = (
        pd.to_numeric(
            subset["jpeg_quality"]
        ).astype(int)
        != expected_quality
    )

    jpeg_quality_mismatch_count += int(
        mismatch.sum()
    )


if (
    jpeg_quality_mismatch_count
    != 0
):
    raise ValueError(
        "STOP: JPEG quality mismatch count = "
        f"{jpeg_quality_mismatch_count}"
    )


# ============================================================
# JPEG ENCODER VALIDATION
# ============================================================

subsampling_mismatch_count = int(
    (
        pd.to_numeric(
            jpeg["jpeg_subsampling"]
        ).astype(int)
        != JPEG_SUBSAMPLING
    ).sum()
)


jpeg_optimize_bool = (
    jpeg["jpeg_optimize"]
    .map(parse_bool)
)

jpeg_progressive_bool = (
    jpeg["jpeg_progressive"]
    .map(parse_bool)
)


optimize_mismatch_count = int(
    (
        jpeg_optimize_bool
        != JPEG_OPTIMIZE
    ).sum()
)


progressive_mismatch_count = int(
    (
        jpeg_progressive_bool
        != JPEG_PROGRESSIVE
    ).sum()
)


encoder_setting_mismatch_count = (
    subsampling_mismatch_count
    + optimize_mismatch_count
    + progressive_mismatch_count
)


if (
    encoder_setting_mismatch_count
    != 0
):
    raise ValueError(
        "STOP: JPEG encoder mismatch. "
        f"subsampling={subsampling_mismatch_count}, "
        f"optimize={optimize_mismatch_count}, "
        f"progressive={progressive_mismatch_count}"
    )


# ============================================================
# PREPARE CLEAN ROWS
# ============================================================

clean_long = clean.copy()

clean_long[
    "corruption_family"
] = "clean_reference"

clean_long[
    "corruption"
] = "clean"

clean_long[
    "condition"
] = "clean"

clean_long[
    "stage"
] = "clean"

clean_long[
    "severity"
] = "clean"

clean_long[
    "stage_index"
] = 0


# Clean is a reference.
# Do NOT invent JPEG corruption parameters.

clean_long[
    "jpeg_quality"
] = pd.NA

clean_long[
    "jpeg_subsampling"
] = pd.NA

clean_long[
    "jpeg_optimize"
] = pd.NA

clean_long[
    "jpeg_progressive"
] = pd.NA


clean_long[
    "normalized_ground_truth"
] = (
    clean_long[
        "ground_truth"
    ].apply(
        normalize_answer
    )
)

clean_long[
    "normalized_generated_answer"
] = (
    clean_long[
        "generated_answer"
    ].apply(
        normalize_answer
    )
)

clean_long[
    "normalized_prediction"
] = (
    clean_long[
        "normalized_generated_answer"
    ]
)

clean_long[
    "is_correct"
] = (
    clean_long[
        "normalized_ground_truth"
    ]
    ==
    clean_long[
        "normalized_generated_answer"
    ]
)

# Compatibility with earlier Blur/Noise schema.
clean_long[
    "correct"
] = (
    clean_long[
        "is_correct"
    ]
)


# ============================================================
# CLEAN 17 / 3 HARD GATE
# ============================================================

clean_correct = int(
    clean_long[
        "is_correct"
    ].sum()
)

clean_incorrect = int(
    (
        ~clean_long[
            "is_correct"
        ]
    ).sum()
)

if (
    clean_correct != 17
    or clean_incorrect != 3
):
    raise ValueError(
        "STOP: Clean correctness mismatch. "
        "Expected 17 / 3, "
        f"found {clean_correct} / "
        f"{clean_incorrect}"
    )


# ============================================================
# PREPARE JPEG ROWS
# ============================================================

jpeg_long = jpeg.copy()

jpeg_long[
    "corruption_family"
] = "jpeg_recompression"

jpeg_long[
    "condition"
] = jpeg_long["severity"]

jpeg_long[
    "stage"
] = jpeg_long["severity"]

jpeg_long[
    "stage_index"
] = (
    jpeg_long["stage"]
    .map(STAGE_INDEX)
)

if (
    jpeg_long[
        "stage_index"
    ].isna().any()
):
    bad = jpeg_long.loc[
        jpeg_long[
            "stage_index"
        ].isna(),
        "stage",
    ].unique()

    raise ValueError(
        "STOP: Unknown JPEG stage(s): "
        f"{bad}"
    )


jpeg_long[
    "normalized_ground_truth"
] = (
    jpeg_long[
        "ground_truth"
    ].apply(
        normalize_answer
    )
)

jpeg_long[
    "normalized_generated_answer"
] = (
    jpeg_long[
        "generated_answer"
    ].apply(
        normalize_answer
    )
)

jpeg_long[
    "normalized_prediction"
] = (
    jpeg_long[
        "normalized_generated_answer"
    ]
)

jpeg_long[
    "is_correct"
] = (
    jpeg_long[
        "normalized_ground_truth"
    ]
    ==
    jpeg_long[
        "normalized_generated_answer"
    ]
)

jpeg_long[
    "correct"
] = (
    jpeg_long[
        "is_correct"
    ]
)


# ============================================================
# SUMMARY ↔ MANIFEST VALIDATION
# ============================================================

manifest_check = jpeg.merge(
    manifest[
        [
            "image_id",
            "question_id",
            "question",
            "ground_truth",
            "severity",
            "jpeg_quality",
            "jpeg_subsampling",
            "jpeg_optimize",
            "jpeg_progressive",
        ]
    ],
    on=[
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
    manifest_check["_merge"]
    == "both"
).all():
    raise ValueError(
        "STOP: JPEG summary and manifest "
        "do not align completely"
    )


manifest_mismatch_count = 0


for field in [
    "question",
    "ground_truth",
]:

    mismatch = (
        manifest_check[
            f"{field}_result"
        ].astype(str)
        !=
        manifest_check[
            f"{field}_manifest"
        ].astype(str)
    )

    manifest_mismatch_count += int(
        mismatch.sum()
    )


for field in [
    "jpeg_quality",
    "jpeg_subsampling",
]:

    mismatch = (
        pd.to_numeric(
            manifest_check[
                f"{field}_result"
            ]
        ).astype(int)
        !=
        pd.to_numeric(
            manifest_check[
                f"{field}_manifest"
            ]
        ).astype(int)
    )

    manifest_mismatch_count += int(
        mismatch.sum()
    )


for field in [
    "jpeg_optimize",
    "jpeg_progressive",
]:

    result_values = (
        manifest_check[
            f"{field}_result"
        ].map(parse_bool)
    )

    manifest_values = (
        manifest_check[
            f"{field}_manifest"
        ].map(parse_bool)
    )

    mismatch = (
        result_values
        != manifest_values
    )

    manifest_mismatch_count += int(
        mismatch.sum()
    )


if (
    manifest_mismatch_count
    != 0
):
    raise ValueError(
        "STOP: JPEG manifest mismatch count = "
        f"{manifest_mismatch_count}"
    )


manifest_alignment_valid = True


# ============================================================
# SUMMARY ↔ JSON VALIDATION
# ============================================================

JSON_FIELDS_TO_CHECK = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "severity",
    "jpeg_quality",
    "jpeg_subsampling",
    "jpeg_optimize",
    "jpeg_progressive",
    "generated_answer",
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
    "num_non_special_answer_tokens",
]


jpeg_json_match_count = 0


for _, row in jpeg.iterrows():

    severity = str(
        row["severity"]
    )

    json_path = (
        JPEG_JSON_ROOT
        / severity
        / (
            f"{row['image_id']}_"
            f"{row['question_id']}.json"
        )
    )

    if not json_path.exists():
        raise ValueError(
            "STOP: Missing JPEG JSON: "
            f"{json_path}"
        )

    data = load_json(
        json_path
    )

    for field in (
        JSON_FIELDS_TO_CHECK
    ):

        if field not in data:
            raise ValueError(
                f"STOP: {field} missing in "
                f"{json_path}"
            )

        if not json_field_matches(
            row[field],
            data[field],
            field,
        ):
            raise ValueError(
                "STOP: JPEG summary/JSON "
                "mismatch\n"
                f"File: {json_path}\n"
                f"Field: {field}\n"
                f"CSV: {row[field]}\n"
                f"JSON: {data[field]}"
            )

    jpeg_json_match_count += 1


if (
    jpeg_json_match_count
    != 60
):
    raise ValueError(
        "STOP: Expected 60 matching JPEG "
        f"JSON rows, found "
        f"{jpeg_json_match_count}"
    )


# ============================================================
# VALIDATED SMOKE ROW CHECK
# ============================================================

smoke = jpeg[
    (
        jpeg["image_id"]
        == SMOKE_REFERENCE[
            "image_id"
        ]
    )
    &
    (
        jpeg["question_id"]
        == SMOKE_REFERENCE[
            "question_id"
        ]
    )
    &
    (
        jpeg["severity"]
        == "mild"
    )
]


if len(smoke) != 1:
    raise ValueError(
        "STOP: Expected exactly one "
        "validated JPEG smoke row"
    )


smoke = smoke.iloc[0]


for field, expected_value in (
    SMOKE_REFERENCE.items()
):

    actual_value = (
        smoke[field]
    )

    if field in CONTINUOUS_METRICS:
        match = numeric_match(
            actual_value,
            expected_value,
        )

    elif field in {
        "jpeg_quality",
        "num_non_special_answer_tokens",
    }:
        match = (
            int(actual_value)
            == int(expected_value)
        )

    else:
        match = (
            str(actual_value)
            == str(expected_value)
        )

    if not match:
        raise ValueError(
            "STOP: Smoke-row mismatch\n"
            f"Field: {field}\n"
            f"Expected: {expected_value}\n"
            f"Observed: {actual_value}"
        )


smoke_row_valid = True


# ============================================================
# CLEAN ↔ JPEG SAMPLE ALIGNMENT
# ============================================================

clean_keys = set(
    make_sample_key(
        clean_long
    )
)

jpeg_keys = set(
    make_sample_key(
        jpeg_long
    )
)


if clean_keys != jpeg_keys:
    raise ValueError(
        "STOP: Clean and JPEG sample IDs "
        "do not match.\n"
        f"Only clean: "
        f"{sorted(clean_keys - jpeg_keys)}\n"
        f"Only JPEG: "
        f"{sorted(jpeg_keys - clean_keys)}"
    )


clean_jpeg_sample_alignment = True


# ============================================================
# BUILD LONG TABLE
# ============================================================

LONG_BASE_COLUMNS = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",

    "corruption_family",
    "corruption",

    "condition",
    "stage",
    "stage_index",
    "severity",

    "jpeg_quality",
    "jpeg_subsampling",
    "jpeg_optimize",
    "jpeg_progressive",

    "generated_answer",
    "normalized_generated_answer",
    "normalized_prediction",
    "normalized_ground_truth",

    "is_correct",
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
            LONG_BASE_COLUMNS
        ],
        jpeg_long[
            LONG_BASE_COLUMNS
        ],
    ],
    ignore_index=True,
)


trajectory_long = (
    trajectory_long
    .sort_values(
        [
            "image_id",
            "question_id",
            "stage_index",
        ]
    )
    .reset_index(
        drop=True
    )
)


trajectory_long[
    "sample_key"
] = make_sample_key(
    trajectory_long
)


# ============================================================
# LONG TABLE STRUCTURAL VALIDATION
# ============================================================

if (
    len(trajectory_long)
    != 80
):
    raise ValueError(
        "STOP: Long table must contain "
        f"80 rows, found "
        f"{len(trajectory_long)}"
    )


stage_counts = (
    trajectory_long[
        "stage"
    ]
    .value_counts()
    .to_dict()
)


for stage in CONDITIONS:
    if (
        stage_counts.get(
            stage,
            0,
        )
        != 20
    ):
        raise ValueError(
            f"STOP: Expected 20 {stage} rows, "
            f"found "
            f"{stage_counts.get(stage, 0)}"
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


sample_row_counts = (
    trajectory_long
    .groupby(
        "sample_key"
    )
    .size()
)


if not (
    sample_row_counts == 4
).all():
    raise ValueError(
        "STOP: Every sample must contain "
        "exactly four stages"
    )


duplicate_count = int(
    trajectory_long
    .duplicated(
        subset=[
            "image_id",
            "question_id",
            "stage",
        ]
    )
    .sum()
)


if duplicate_count != 0:
    raise ValueError(
        "STOP: Duplicate sample-stage count = "
        f"{duplicate_count}"
    )


missing_stage_count = 0

expected_stage_set = set(
    CONDITIONS
)


for _, group in (
    trajectory_long
    .groupby(
        "sample_key"
    )
):

    observed = set(
        group["stage"]
    )

    missing_stage_count += len(
        expected_stage_set
        - observed
    )


if (
    missing_stage_count
    != 0
):
    raise ValueError(
        "STOP: Missing stage count = "
        f"{missing_stage_count}"
    )


# ============================================================
# QUESTION / GROUND TRUTH CONSISTENCY
# ============================================================

question_gt_mismatch_count = 0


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
        question_gt_mismatch_count += 1

    if (
        group[
            "ground_truth"
        ].astype(str).nunique()
        != 1
    ):
        question_gt_mismatch_count += 1


if (
    question_gt_mismatch_count
    != 0
):
    raise ValueError(
        "STOP: Question/ground-truth "
        "mismatch count = "
        f"{question_gt_mismatch_count}"
    )


# ============================================================
# METRIC FINITENESS
# ============================================================

nan_inf_count = 0


for metric in CONTINUOUS_METRICS:

    values = pd.to_numeric(
        trajectory_long[
            metric
        ],
        errors="coerce",
    )

    invalid = (
        values.isna()
        |
        ~np.isfinite(values)
    )

    nan_inf_count += int(
        invalid.sum()
    )


if nan_inf_count != 0:
    raise ValueError(
        "STOP: NaN/Inf count in "
        "continuous metrics = "
        f"{nan_inf_count}"
    )


# ============================================================
# CLEAN METRIC REPRODUCTION
# ============================================================

reconstructed_clean = (
    trajectory_long[
        trajectory_long[
            "stage"
        ]
        == "clean"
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
# ADD TRAJECTORY FIELDS TO LONG TABLE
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


for _, group in (
    trajectory_long
    .groupby(
        "sample_key",
        sort=False,
    )
):

    group = group.sort_values(
        "stage_index"
    )

    indices = list(
        group.index
    )

    clean_idx = indices[0]

    clean_answer = (
        trajectory_long.loc[
            clean_idx,
            "normalized_generated_answer",
        ]
    )

    clean_metric_values = {
        metric: float(
            trajectory_long.loc[
                clean_idx,
                metric,
            ]
        )
        for metric
        in CONTINUOUS_METRICS
    }


    for position, idx in enumerate(
        indices
    ):

        current_answer = (
            trajectory_long.loc[
                idx,
                "normalized_generated_answer",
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

            continue


        previous_idx = (
            indices[
                position - 1
            ]
        )

        previous_answer = (
            trajectory_long.loc[
                previous_idx,
                "normalized_generated_answer",
            ]
        )


        trajectory_long.loc[
            idx,
            "answer_changed_from_clean",
        ] = (
            current_answer
            != clean_answer
        )


        trajectory_long.loc[
            idx,
            "answer_changed_from_previous",
        ] = (
            current_answer
            != previous_answer
        )


        trajectory_long.loc[
            idx,
            "correctness_transition_from_previous",
        ] = correctness_transition(
            trajectory_long.loc[
                previous_idx,
                "is_correct",
            ],
            trajectory_long.loc[
                idx,
                "is_correct",
            ],
        )


        for metric in (
            CONTINUOUS_METRICS
        ):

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

            clean_value = (
                clean_metric_values[
                    metric
                ]
            )


            trajectory_long.loc[
                idx,
                f"delta_{metric}_from_clean",
            ] = (
                current_value
                - clean_value
            )


            trajectory_long.loc[
                idx,
                f"delta_{metric}_from_previous",
            ] = (
                current_value
                - previous_value
            )


# ============================================================
# BUILD WIDE TABLE
# ============================================================

wide_rows = []


for _, group in (
    trajectory_long
    .groupby(
        "sample_key"
    )
):

    group = group.sort_values(
        "stage_index"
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

    stages = {}


    for _, stage_row in (
        group.iterrows()
    ):

        stage = (
            stage_row["stage"]
        )

        stages[
            stage
        ] = stage_row


        row[
            f"{stage}_answer"
        ] = (
            stage_row[
                "generated_answer"
            ]
        )

        row[
            f"{stage}_normalized_prediction"
        ] = (
            stage_row[
                "normalized_generated_answer"
            ]
        )

        row[
            f"{stage}_correct"
        ] = bool(
            stage_row[
                "is_correct"
            ]
        )


        row[
            f"{stage}_jpeg_quality"
        ] = (
            stage_row[
                "jpeg_quality"
            ]
        )

        row[
            f"{stage}_jpeg_subsampling"
        ] = (
            stage_row[
                "jpeg_subsampling"
            ]
        )

        row[
            f"{stage}_jpeg_optimize"
        ] = (
            stage_row[
                "jpeg_optimize"
            ]
        )

        row[
            f"{stage}_jpeg_progressive"
        ] = (
            stage_row[
                "jpeg_progressive"
            ]
        )


        row[
            f"{stage}_answer_changed_from_clean"
        ] = bool(
            stage_row[
                "answer_changed_from_clean"
            ]
        )

        row[
            f"{stage}_answer_changed_from_previous"
        ] = bool(
            stage_row[
                "answer_changed_from_previous"
            ]
        )

        row[
            f"{stage}_correctness_transition_from_previous"
        ] = (
            stage_row[
                "correctness_transition_from_previous"
            ]
        )


        for metric in ALL_METRICS:

            row[
                f"{stage}_{metric}"
            ] = (
                stage_row[
                    metric
                ]
            )


        for metric in (
            CONTINUOUS_METRICS
        ):

            row[
                f"{stage}_delta_{metric}_from_clean"
            ] = float(
                stage_row[
                    f"delta_{metric}_from_clean"
                ]
            )

            row[
                f"{stage}_delta_{metric}_from_previous"
            ] = float(
                stage_row[
                    f"delta_{metric}_from_previous"
                ]
            )


    clean_ok = bool(
        stages[
            "clean"
        ]["is_correct"]
    )

    mild_ok = bool(
        stages[
            "mild"
        ]["is_correct"]
    )

    medium_ok = bool(
        stages[
            "medium"
        ]["is_correct"]
    )

    severe_ok = bool(
        stages[
            "severe"
        ]["is_correct"]
    )


    # --------------------------------------------------------
    # FIRST FAILURE
    # --------------------------------------------------------

    if not clean_ok:

        first_failure_stage = (
            "clean"
        )

        first_corruption_failure = (
            "already_incorrect_clean"
        )

    elif not mild_ok:

        first_failure_stage = (
            "mild"
        )

        first_corruption_failure = (
            "mild"
        )

    elif not medium_ok:

        first_failure_stage = (
            "medium"
        )

        first_corruption_failure = (
            "medium"
        )

    elif not severe_ok:

        first_failure_stage = (
            "severe"
        )

        first_corruption_failure = (
            "severe"
        )

    else:

        first_failure_stage = (
            "never"
        )

        first_corruption_failure = (
            "none"
        )


    row[
        "first_failure_stage"
    ] = first_failure_stage

    row[
        "first_failure_severity"
    ] = first_failure_stage

    row[
        "first_corruption_failure_severity"
    ] = first_corruption_failure


    # --------------------------------------------------------
    # EVER FAILED UNDER CORRUPTION
    # --------------------------------------------------------

    corrupted_correctness = [
        mild_ok,
        medium_ok,
        severe_ok,
    ]

    row[
        "ever_failed_under_corruption"
    ] = any(
        not value
        for value
        in corrupted_correctness
    )


    # --------------------------------------------------------
    # RECOVERY AFTER A CORRUPTED STAGE WAS INCORRECT
    # --------------------------------------------------------

    seen_corrupted_incorrect = False
    recovered_after_failure = False

    for value in (
        corrupted_correctness
    ):

        if not value:
            seen_corrupted_incorrect = True

        elif seen_corrupted_incorrect:
            recovered_after_failure = True


    row[
        "ever_recovered_after_failure"
    ] = (
        recovered_after_failure
    )


    row[
        "final_severe_correct"
    ] = severe_ok


    wide_rows.append(
        row
    )


trajectory_wide = (
    pd.DataFrame(
        wide_rows
    )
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

if (
    len(trajectory_wide)
    != 20
):
    raise ValueError(
        "STOP: Wide table must contain "
        f"20 rows, found "
        f"{len(trajectory_wide)}"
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
# CORRECTNESS COUNTS
# ============================================================

correctness_counts = {}


for stage in CONDITIONS:

    subset = trajectory_long[
        trajectory_long[
            "stage"
        ]
        == stage
    ]

    correct_count = int(
        subset[
            "is_correct"
        ].sum()
    )

    incorrect_count = int(
        (
            ~subset[
                "is_correct"
            ]
        ).sum()
    )

    correctness_counts[
        stage
    ] = {
        "correct":
            correct_count,

        "incorrect":
            incorrect_count,
    }


# ============================================================
# REQUIRED CORRECTNESS HARD GATES
# ============================================================

for stage in CONDITIONS:

    expected_correct, expected_incorrect = (
        EXPECTED_CORRECTNESS[
            stage
        ]
    )

    observed_correct = (
        correctness_counts[
            stage
        ]["correct"]
    )

    observed_incorrect = (
        correctness_counts[
            stage
        ]["incorrect"]
    )

    if (
        observed_correct
        != expected_correct
        or observed_incorrect
        != expected_incorrect
    ):
        raise ValueError(
            "STOP: JPEG correctness mismatch "
            f"for {stage}. "
            f"Expected "
            f"{expected_correct}/{expected_incorrect}, "
            f"found "
            f"{observed_correct}/{observed_incorrect}"
        )


# ============================================================
# FIRST FAILURE / RECOVERY COUNTS
# ============================================================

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


recovery_count = int(
    trajectory_wide[
        "ever_recovered_after_failure"
    ].sum()
)


# ============================================================
# KNOWN CLEAN-BASELINE ERRORS
# ============================================================

KNOWN_CLEAN_ERRORS = {
    "2340293",
    "2385984",
    "713470",
}


known_clean_rows = (
    trajectory_wide[
        trajectory_wide[
            "image_id"
        ].isin(
            KNOWN_CLEAN_ERRORS
        )
    ]
)


if len(
    known_clean_rows
) != 3:
    raise ValueError(
        "STOP: Could not locate all three "
        "known clean-baseline errors"
    )


for _, row in (
    known_clean_rows.iterrows()
):

    if (
        row[
            "first_failure_stage"
        ]
        != "clean"
    ):
        raise ValueError(
            "STOP: Known clean error "
            f"{row['image_id']} does not have "
            "first_failure_stage=clean"
        )

    if (
        row[
            "first_corruption_failure_severity"
        ]
        != "already_incorrect_clean"
    ):
        raise ValueError(
            "STOP: Clean error "
            f"{row['image_id']} was incorrectly "
            "attributed to JPEG corruption"
        )


clean_error_handling_valid = True


# ============================================================
# SAVE DERIVED OUTPUTS
# ============================================================

trajectory_long_output = (
    trajectory_long.drop(
        columns=[
            "sample_key",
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
# VALIDATION SUMMARY
# ============================================================

validation_summary = {
    "analysis_family":
        "jpeg_recompression",

    "validated_source_commit":
        "de6bed5",

    "jpeg_quality_mapping": {
        "mild": 70,
        "medium": 40,
        "severe": 15,
    },

    "jpeg_encoder_settings": {
        "subsampling": 2,
        "optimize": False,
        "progressive": False,
    },

    "correctness_counts":
        correctness_counts,

    "first_failure_stage_counts":
        first_failure_counts,

    "first_corruption_failure_counts":
        first_corruption_failure_counts,

    "recovery_sample_count":
        recovery_count,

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

    "stage_counts": {
        key: int(value)
        for key, value
        in stage_counts.items()
    },

    "duplicate_sample_stage_count":
        int(
            duplicate_count
        ),

    "missing_sample_stage_count":
        int(
            missing_stage_count
        ),

    "question_ground_truth_mismatch_count":
        int(
            question_gt_mismatch_count
        ),

    "jpeg_quality_mismatch_count":
        int(
            jpeg_quality_mismatch_count
        ),

    "jpeg_subsampling_mismatch_count":
        int(
            subsampling_mismatch_count
        ),

    "jpeg_optimize_mismatch_count":
        int(
            optimize_mismatch_count
        ),

    "jpeg_progressive_mismatch_count":
        int(
            progressive_mismatch_count
        ),

    "encoder_setting_mismatch_count":
        int(
            encoder_setting_mismatch_count
        ),

    "nan_inf_continuous_metric_count":
        int(
            nan_inf_count
        ),

    "clean_metrics_match":
        bool(
            clean_metrics_match
        ),

    "clean_jpeg_sample_alignment":
        bool(
            clean_jpeg_sample_alignment
        ),

    "manifest_alignment_valid":
        bool(
            manifest_alignment_valid
        ),

    "jpeg_rows_matching_summary_and_json":
        int(
            jpeg_json_match_count
        ),

    "jpeg_summary_json_match":
        bool(
            jpeg_json_match_count
            == 60
        ),

    "smoke_row_valid":
        bool(
            smoke_row_valid
        ),

    "clean_baseline_error_handling_valid":
        bool(
            clean_error_handling_valid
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
) as file:

    json.dump(
        validation_summary,
        file,
        indent=2,
    )


# ============================================================
# FINAL REPORT
# ============================================================

print(
    "\n=========================================="
)

print(
    "JPEG RECOMPRESSION ANALYSIS CHECKPOINT"
)

print(
    "=========================================="
)


for stage in CONDITIONS:

    counts = (
        correctness_counts[
            stage
        ]
    )

    print(
        f"{stage.upper():7s}: "
        f"{counts['correct']} correct / "
        f"{counts['incorrect']} incorrect"
    )


print(
    "\nFirst failure stage:"
)


for stage in [
    "clean",
    "mild",
    "medium",
    "severe",
    "never",
]:

    print(
        f"{stage:7s}: "
        f"{first_failure_counts.get(stage, 0)}"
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
    "Stage counts:",
    stage_counts,
)

print(
    "Duplicates:",
    duplicate_count,
)

print(
    "Missing stages:",
    missing_stage_count,
)

print(
    "Question/GT mismatches:",
    question_gt_mismatch_count,
)

print(
    "JPEG quality mismatches:",
    jpeg_quality_mismatch_count,
)

print(
    "JPEG subsampling mismatches:",
    subsampling_mismatch_count,
)

print(
    "JPEG optimize mismatches:",
    optimize_mismatch_count,
)

print(
    "JPEG progressive mismatches:",
    progressive_mismatch_count,
)

print(
    "NaN/Inf:",
    nan_inf_count,
)

print(
    "Clean metrics match:",
    clean_metrics_match,
)

print(
    "Clean/JPEG sample alignment:",
    clean_jpeg_sample_alignment,
)

print(
    "Manifest alignment:",
    manifest_alignment_valid,
)

print(
    "JPEG JSON rows matched:",
    jpeg_json_match_count,
    "/ 60",
)

print(
    "Smoke row valid:",
    smoke_row_valid,
)

print(
    "Clean-error handling valid:",
    clean_error_handling_valid,
)

print(
    "Recovery samples:",
    recovery_count,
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
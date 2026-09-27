import os
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. Load wide trajectory file
# ---------------------------------------------------------

df = pd.read_csv("results/blur_analysis/trajectory_wide.csv")

output_dir = "results/blur_analysis/early_warning_analysis"
os.makedirs(output_dir, exist_ok=True)

# ---------------------------------------------------------
# 2. Keep only samples that were correct on clean images
# ---------------------------------------------------------
# Reason:
# If a sample is already wrong on clean, it cannot help us study
# whether degradation gives an EARLY warning before failure.

clean_correct_df = df[df["clean_correct"] == True].copy()

print("Total samples:", len(df))
print("Clean-correct samples used for early-warning analysis:",
      len(clean_correct_df))

print("\nFailure groups:")
print(clean_correct_df["first_failure_severity"].value_counts())


# ---------------------------------------------------------
# 3. Create a simple sample-level early-warning table
# ---------------------------------------------------------

important_columns = [
    "image_id",
    "question",
    "ground_truth",

    "clean_answer",
    "mild_answer",
    "medium_answer",
    "severe_answer",

    "clean_correct",
    "mild_correct",
    "medium_correct",
    "severe_correct",

    "first_failure_severity",

    # Main confidence signal
    "clean_mean_generated_token_probability",
    "mild_mean_generated_token_probability",
    "medium_mean_generated_token_probability",
    "severe_mean_generated_token_probability",

    # Main entropy signal
    "clean_mean_predictive_entropy",
    "mild_mean_predictive_entropy",
    "medium_mean_predictive_entropy",
    "severe_mean_predictive_entropy",

    # Main NLL signal
    "clean_mean_token_nll",
    "mild_mean_token_nll",
    "medium_mean_token_nll",
    "severe_mean_token_nll",

    # Changes from clean
    "delta_mild_mean_generated_token_probability",
    "delta_mild_mean_predictive_entropy",
    "delta_mild_mean_token_nll",

    "delta_medium_mean_generated_token_probability",
    "delta_medium_mean_predictive_entropy",
    "delta_medium_mean_token_nll",

    "delta_severe_mean_generated_token_probability",
    "delta_severe_mean_predictive_entropy",
    "delta_severe_mean_token_nll",

    # Did answer itself change?
    "answer_changed_from_clean_mild",
    "answer_changed_from_clean_medium",
    "answer_changed_from_clean_severe",
]

sample_table = clean_correct_df[important_columns].copy()

sample_table.to_csv(
    f"{output_dir}/sample_level_early_warning.csv",
    index=False
)


# ---------------------------------------------------------
# 4. Group samples by FIRST FAILURE
# ---------------------------------------------------------

groups_to_use = ["medium", "severe", "never"]

group_df = clean_correct_df[
    clean_correct_df["first_failure_severity"].isin(groups_to_use)
].copy()


# ---------------------------------------------------------
# 5. Calculate mean signal trajectories for each group
# ---------------------------------------------------------

records = []

for failure_group in groups_to_use:

    temp = group_df[
        group_df["first_failure_severity"] == failure_group
    ]

    if len(temp) == 0:
        continue

    for condition in ["clean", "mild", "medium", "severe"]:

        records.append({
            "first_failure_group": failure_group,
            "condition": condition,
            "count": len(temp),

            "mean_probability":
                temp[
                    f"{condition}_mean_generated_token_probability"
                ].mean(),

            "mean_entropy":
                temp[
                    f"{condition}_mean_predictive_entropy"
                ].mean(),

            "mean_nll":
                temp[
                    f"{condition}_mean_token_nll"
                ].mean(),
        })

group_summary = pd.DataFrame(records)

group_summary.to_csv(
    f"{output_dir}/failure_group_signal_summary.csv",
    index=False
)


# ---------------------------------------------------------
# 6. ENTROPY TRAJECTORY BY FAILURE GROUP
# ---------------------------------------------------------

plt.figure(figsize=(9, 6))

for failure_group in groups_to_use:

    temp = group_summary[
        group_summary["first_failure_group"] == failure_group
    ]

    if len(temp) == 0:
        continue

    plt.plot(
        temp["condition"],
        temp["mean_entropy"],
        marker="o",
        label=f"First failure: {failure_group}"
    )

plt.xlabel("Blur severity")
plt.ylabel("Mean predictive entropy")
plt.title("Entropy Trajectory by First-Failure Group")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    f"{output_dir}/entropy_by_failure_group.png",
    dpi=200
)

plt.close()


# ---------------------------------------------------------
# 7. CONFIDENCE TRAJECTORY BY FAILURE GROUP
# ---------------------------------------------------------

plt.figure(figsize=(9, 6))

for failure_group in groups_to_use:

    temp = group_summary[
        group_summary["first_failure_group"] == failure_group
    ]

    if len(temp) == 0:
        continue

    plt.plot(
        temp["condition"],
        temp["mean_probability"],
        marker="o",
        label=f"First failure: {failure_group}"
    )

plt.xlabel("Blur severity")
plt.ylabel("Mean generated token probability")
plt.title("Confidence Trajectory by First-Failure Group")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    f"{output_dir}/confidence_by_failure_group.png",
    dpi=200
)

plt.close()


# ---------------------------------------------------------
# 8. NLL TRAJECTORY BY FAILURE GROUP
# ---------------------------------------------------------

plt.figure(figsize=(9, 6))

for failure_group in groups_to_use:

    temp = group_summary[
        group_summary["first_failure_group"] == failure_group
    ]

    if len(temp) == 0:
        continue

    plt.plot(
        temp["condition"],
        temp["mean_nll"],
        marker="o",
        label=f"First failure: {failure_group}"
    )

plt.xlabel("Blur severity")
plt.ylabel("Mean token NLL")
plt.title("NLL Trajectory by First-Failure Group")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    f"{output_dir}/nll_by_failure_group.png",
    dpi=200
)

plt.close()


# ---------------------------------------------------------
# 9. THE MOST IMPORTANT PART:
# Compare MILD signals for future failures vs never-failing samples
# ---------------------------------------------------------

mild_warning_summary = (
    group_df.groupby("first_failure_severity")
    .agg(
        sample_count=("image_id", "count"),

        mild_accuracy=("mild_correct", "mean"),

        mild_mean_probability=(
            "mild_mean_generated_token_probability",
            "mean"
        ),

        mild_entropy=(
            "mild_mean_predictive_entropy",
            "mean"
        ),

        mild_nll=(
            "mild_mean_token_nll",
            "mean"
        ),

        mild_delta_probability=(
            "delta_mild_mean_generated_token_probability",
            "mean"
        ),

        mild_delta_entropy=(
            "delta_mild_mean_predictive_entropy",
            "mean"
        ),

        mild_delta_nll=(
            "delta_mild_mean_token_nll",
            "mean"
        ),
    )
    .reset_index()
)

mild_warning_summary.to_csv(
    f"{output_dir}/mild_pre_failure_comparison.csv",
    index=False
)


print("\nEarly-warning analysis completed.")

print("\nOpen this folder:")
print(output_dir)

print("\nMost important files:")
print("1. mild_pre_failure_comparison.csv")
print("2. entropy_by_failure_group.png")
print("3. sample_level_early_warning.csv")


# ============================================================
# 10. CREATE SEPARATE SAMPLE-LEVEL CSV FILES
# ============================================================

# These are the columns that are useful for manual inspection.
# We keep:
# - identity
# - answers
# - correctness
# - main confidence/uncertainty signals
# - change from clean
# - first failure severity

important_sample_columns = [

    # Sample identification
    "image_id",
    "question",
    "ground_truth",

    # CLEAN condition
    "clean_answer",
    "clean_correct",
    "clean_mean_generated_token_probability",
    "clean_min_generated_token_probability",
    "clean_mean_predictive_entropy",
    "clean_max_predictive_entropy",
    "clean_mean_token_nll",

    # MILD condition
    "mild_answer",
    "mild_correct",
    "mild_mean_generated_token_probability",
    "mild_min_generated_token_probability",
    "mild_mean_predictive_entropy",
    "mild_max_predictive_entropy",
    "mild_mean_token_nll",

    "delta_mild_mean_generated_token_probability",
    "delta_mild_mean_predictive_entropy",
    "delta_mild_mean_token_nll",

    # MEDIUM condition
    "medium_answer",
    "medium_correct",
    "medium_mean_generated_token_probability",
    "medium_min_generated_token_probability",
    "medium_mean_predictive_entropy",
    "medium_max_predictive_entropy",
    "medium_mean_token_nll",

    "delta_medium_mean_generated_token_probability",
    "delta_medium_min_generated_token_probability",
    "delta_medium_mean_predictive_entropy",
    "delta_medium_max_predictive_entropy",
    "delta_medium_mean_token_nll",

    # SEVERE condition
    "severe_answer",
    "severe_correct",
    "severe_mean_generated_token_probability",
    "severe_min_generated_token_probability",
    "severe_mean_predictive_entropy",
    "severe_max_predictive_entropy",
    "severe_mean_token_nll",

    "delta_severe_mean_generated_token_probability",
    "delta_severe_min_generated_token_probability",
    "delta_severe_mean_predictive_entropy",
    "delta_severe_max_predictive_entropy",
    "delta_severe_mean_token_nll",

    # Important summary
    "first_failure_severity"
]


# ------------------------------------------------------------
# A. Samples whose first failure happened at MEDIUM
# ------------------------------------------------------------

medium_failure_samples = clean_correct_df[
    clean_correct_df["first_failure_severity"] == "medium"
][important_sample_columns].copy()

medium_failure_samples.to_csv(
    f"{output_dir}/medium_failure_samples.csv",
    index=False
)


# ------------------------------------------------------------
# B. Samples whose first failure happened at SEVERE
# ------------------------------------------------------------

severe_failure_samples = clean_correct_df[
    clean_correct_df["first_failure_severity"] == "severe"
][important_sample_columns].copy()

severe_failure_samples.to_csv(
    f"{output_dir}/severe_failure_samples.csv",
    index=False
)


# ------------------------------------------------------------
# C. Samples that NEVER failed
# ------------------------------------------------------------

never_failure_samples = clean_correct_df[
    clean_correct_df["first_failure_severity"] == "never"
][important_sample_columns].copy()

never_failure_samples.to_csv(
    f"{output_dir}/never_failure_samples.csv",
    index=False
)


print("\nSeparate sample files created:")
print(
    f"Medium failure samples: {len(medium_failure_samples)}"
)
print(
    f"Severe failure samples: {len(severe_failure_samples)}"
)
print(
    f"Never failure samples: {len(never_failure_samples)}"
)
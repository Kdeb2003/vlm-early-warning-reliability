from pathlib import Path
import pandas as pd


# -------------------------------------------------------
# Find the by_corruption/failure_groups directory
# -------------------------------------------------------

matches = list(Path("results").glob("**/by_corruption/failure_groups"))

if len(matches) == 0:
    raise FileNotFoundError(
        "Could not find results/**/by_corruption/failure_groups"
    )

if len(matches) > 1:
    print("Multiple failure_groups directories found:")
    for x in matches:
        print(" ", x)
    raise RuntimeError("Please keep/set the correct BASE path manually.")

BASE = matches[0]

print("\nUsing:")
print(BASE)


# -------------------------------------------------------
# Corruption definitions
# -------------------------------------------------------

CONFIG = {
    "blur": {
        "analysis_family": "blur",
        "corruption": "gaussian_blur",
        "prefix": "blur",
    },

    "darkness": {
        "analysis_family": "darkness",
        "corruption": "brightness_reduction",
        "prefix": "darkness",
    },

    "jpeg": {
        "analysis_family": "jpeg",
        "corruption": "jpeg_recompression",
        "prefix": "jpeg",
    },

    "noise": {
        "analysis_family": "noise",
        "corruption": "gaussian_noise",
        "prefix": "noise",
    },
}


SEVERITIES = ["mild", "medium", "severe"]

summary_rows = []


# -------------------------------------------------------
# Process each corruption separately
# -------------------------------------------------------

for folder_name, cfg in CONFIG.items():

    folder = BASE / folder_name

    if not folder.exists():
        print(f"\nWARNING: folder not found: {folder}")
        continue

    print("\n" + "=" * 70)
    print(f"PROCESSING {folder_name.upper()}")
    print("=" * 70)

    for severity in SEVERITIES:

        # Look for the original generic file first
        source = folder / f"first_fail_{severity}.csv"

        if not source.exists():
            print(f"\nMissing source: {source}")
            continue

        df = pd.read_csv(source)

        # ------------------------------------------------
        # STRICT FILTER 1:
        # Only the requested corruption family
        # ------------------------------------------------

        df = df[
            df["analysis_family"].astype(str).str.lower()
            == cfg["analysis_family"].lower()
        ].copy()

        # ------------------------------------------------
        # STRICT FILTER 2:
        # Only the requested first-failure stage
        # ------------------------------------------------

        df = df[
            df["first_failure_severity"].astype(str).str.lower()
            == severity
        ].copy()

        # ------------------------------------------------
        # STRICT FILTER 3:
        # Keep only 3B and 7B failure trajectories
        # ------------------------------------------------

        df = df[
            df["failure_model"].isin(["3B", "7B"])
        ].copy()

        # ------------------------------------------------
        # STRICT FILTER 4:
        # CLEAN rows are allowed.
        # Every corrupted row MUST belong to this corruption.
        # ------------------------------------------------

        is_clean = (
            df["analysis_stage"].astype(str).str.lower() == "clean"
        )

        correct_corruption = (
            df["corruption"].astype(str).str.lower()
            == cfg["corruption"].lower()
        )

        df = df[
            is_clean | correct_corruption
        ].copy()

        # ------------------------------------------------
        # Remove accidental duplicate trajectory rows
        # ------------------------------------------------

        dedupe_cols = [
            c for c in [
                "failure_model",
                "image_id",
                "question_id",
                "analysis_stage",
            ]
            if c in df.columns
        ]

        df = df.drop_duplicates(subset=dedupe_cols)

        # ------------------------------------------------
        # Sort clean -> mild -> medium -> severe
        # ------------------------------------------------

        sort_cols = [
            c for c in [
                "failure_model",
                "image_id",
                "question_id",
                "stage_order",
            ]
            if c in df.columns
        ]

        df = df.sort_values(sort_cols).reset_index(drop=True)

        # ------------------------------------------------
        # Save explicit 3B vs 7B comparison file
        # ------------------------------------------------

        output = folder / (
            f"{cfg['prefix']}_first_fail_"
            f"{severity}_3B_vs_7B.csv"
        )

        df.to_csv(output, index=False)

        # ------------------------------------------------
        # Count MODEL-SPECIFIC failure trajectories
        # Do NOT count rows, because each trajectory
        # normally contains clean+mild+medium+severe.
        # ------------------------------------------------

        trajectory_cols = [
            c for c in [
                "failure_model",
                "image_id",
                "question_id",
            ]
            if c in df.columns
        ]

        trajectories = df[trajectory_cols].drop_duplicates()

        count_3b = (
            trajectories["failure_model"]
            .eq("3B")
            .sum()
            if len(trajectories)
            else 0
        )

        count_7b = (
            trajectories["failure_model"]
            .eq("7B")
            .sum()
            if len(trajectories)
            else 0
        )

        print(f"\n{folder_name.upper()} - FIRST FAIL {severity.upper()}")
        print(f"Rows written : {len(df)}")
        print(f"3B failures  : {count_3b}")
        print(f"7B failures  : {count_7b}")
        print(f"Saved        : {output}")

        # ------------------------------------------------
        # Final contamination check
        # ------------------------------------------------

        corrupted_rows = df[
            df["analysis_stage"].astype(str).str.lower()
            != "clean"
        ]

        unexpected = set(
            corrupted_rows["corruption"].dropna().astype(str)
        ) - {cfg["corruption"]}

        if unexpected:
            raise ValueError(
                f"CONTAMINATION FOUND in {output}: {unexpected}"
            )

        summary_rows.append({
            "corruption": folder_name,
            "first_failure_severity": severity,
            "3B_failure_trajectories": int(count_3b),
            "7B_failure_trajectories": int(count_7b),
            "rows_in_output": len(df),
            "expected_corruption": cfg["corruption"],
        })


# -------------------------------------------------------
# Save overall comparison summary
# -------------------------------------------------------

summary = pd.DataFrame(summary_rows)

summary_path = BASE / "failure_counts_3B_vs_7B_by_corruption.csv"

summary.to_csv(summary_path, index=False)

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)

print("\nSummary saved to:")
print(summary_path)

print("\n3B vs 7B failure counts:")
print(summary.to_string(index=False))
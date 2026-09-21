from pathlib import Path
import string

import pandas as pd


# Input: temporary copy of Kushal's clean results
INPUT_CSV = Path("/tmp/clean_pilot_summary.csv")

# Output: our new scored clean-analysis file
OUTPUT_CSV = Path("results/clean_analysis/scored_summary.csv")
GROUP_OUTPUT_CSV = Path("results/clean_analysis/group_summary.csv")


def normalize_answer(text):
    """
    Frozen clean-scoring normalization:
    1. convert to lowercase
    2. remove leading/trailing whitespace
    3. remove punctuation
    4. collapse repeated whitespace
    """
    text = str(text).lower().strip()

    # Remove punctuation such as . , ? ! etc.
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Replace repeated spaces with one space
    text = " ".join(text.split())

    return text


def main():
    # Read Kushal's clean results.
    # Keep image_id and question_id as text so leading zeros are preserved.
    df = pd.read_csv(
        INPUT_CSV,
        dtype={
            "image_id": str,
            "question_id": str,
        },
    )

    # Safety checks: our frozen pilot must contain exactly 20 samples.
    assert len(df) == 20, f"Expected 20 rows, found {len(df)}"
    assert df["image_id"].nunique() == 20, "Expected 20 unique image IDs"

    # Normalize the true answer and Qwen's generated answer.
    df["normalized_ground_truth"] = df["ground_truth"].apply(normalize_answer)
    df["normalized_prediction"] = df["generated_answer"].apply(normalize_answer)

    # Exact comparison after normalization.
    df["clean_correct"] = (
        df["normalized_ground_truth"] == df["normalized_prediction"]
    )

    # Keep the columns required for the clean scoring analysis.
    scored_df = df[
        [
            "image_id",
            "question_id",
            "question",
            "ground_truth",
            "generated_answer",
            "normalized_ground_truth",
            "normalized_prediction",
            "clean_correct",
            "mean_generated_token_probability",
            "min_generated_token_probability",
            "mean_predictive_entropy",
        ]
    ]

    # Create the output directory if needed.
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    # Save our derived result. Kushal's original file is not changed.
    scored_df.to_csv(OUTPUT_CSV, index=False)

        # Metrics already produced by Kushal's clean uncertainty pipeline.
    metrics = [
        "mean_generated_token_probability",
        "min_generated_token_probability",
        "mean_predictive_entropy",
    ]

    # Define the three groups we want to describe.
    groups = {
        "all": scored_df,
        "clean_correct": scored_df[scored_df["clean_correct"]],
        "clean_incorrect": scored_df[~scored_df["clean_correct"]],
    }

    group_rows = []

    for group_name, group_df in groups.items():
        row = {
            "group": group_name,
            "count": len(group_df),
        }

        for metric in metrics:
            row[f"{metric}_mean"] = group_df[metric].mean()
            row[f"{metric}_median"] = group_df[metric].median()

        group_rows.append(row)

    group_summary_df = pd.DataFrame(group_rows)

    # Save the descriptive clean-baseline summary.
    group_summary_df.to_csv(GROUP_OUTPUT_CSV, index=False)


    # Print a simple result summary.
    correct_count = int(scored_df["clean_correct"].sum())
    incorrect_df = scored_df[~scored_df["clean_correct"]]

    print(f"Total samples: {len(scored_df)}")
    print(f"Clean correct: {correct_count}")
    print(f"Clean incorrect: {len(incorrect_df)}")

    print("\nIncorrect samples:")
    for _, row in incorrect_df.iterrows():
        print(
            f"image_id={row['image_id']}, "
            f"question_id={row['question_id']}, "
            f"ground_truth={row['ground_truth']!r}, "
            f"prediction={row['generated_answer']!r}"
        )

    print(f"\nSaved scored results to: {OUTPUT_CSV}")
    print(f"Saved group summary to: {GROUP_OUTPUT_CSV}")


if __name__ == "__main__":
    main()
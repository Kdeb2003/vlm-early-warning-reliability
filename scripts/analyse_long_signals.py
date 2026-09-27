import os
import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("results/blur_analysis/trajectory_long.csv")

# Create output folder
output_dir = "results/blur_analysis/analysis_outputs"
os.makedirs(output_dir, exist_ok=True)

# Correct order
condition_order = ["clean", "mild", "medium", "severe"]

# -------------------------
# 1. Accuracy summary
# -------------------------
accuracy_summary = (
    df.groupby("condition")["correct"]
    .agg(total="count", correct_count="sum", accuracy="mean")
    .reindex(condition_order)
    .reset_index()
)

accuracy_summary["accuracy_percent"] = accuracy_summary["accuracy"] * 100

accuracy_summary.to_csv(
    f"{output_dir}/accuracy_by_condition.csv",
    index=False
)

# Plot accuracy
plt.figure(figsize=(7, 5))
plt.plot(
    accuracy_summary["condition"],
    accuracy_summary["accuracy_percent"],
    marker="o"
)
plt.xlabel("Condition")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy Across Blur Severity")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{output_dir}/accuracy_by_condition.png")
plt.close()

print("Analysis completed.")
print(f"Open this folder: {output_dir}")


# -------------------------
# 2. Main uncertainty signal summary
# -------------------------

signal_summary = (
    df.groupby("condition")[
        [
            "mean_generated_token_probability",
            "mean_predictive_entropy",
            "mean_token_nll",
        ]
    ]
    .mean()
    .reindex(condition_order)
    .reset_index()
)

signal_summary.to_csv(
    f"{output_dir}/signal_summary_by_condition.csv",
    index=False
)

# -------------------------
# 3. Confidence plot
# -------------------------

plt.figure(figsize=(7, 5))
plt.plot(
    signal_summary["condition"],
    signal_summary["mean_generated_token_probability"],
    marker="o"
)
plt.xlabel("Blur condition")
plt.ylabel("Mean generated token probability")
plt.title("Model Confidence Across Blur Severity")
plt.grid(True)
plt.tight_layout()
plt.savefig(
    f"{output_dir}/mean_probability_by_condition.png"
)
plt.close()

# -------------------------
# 4. Predictive entropy plot
# -------------------------

plt.figure(figsize=(7, 5))
plt.plot(
    signal_summary["condition"],
    signal_summary["mean_predictive_entropy"],
    marker="o"
)
plt.xlabel("Blur condition")
plt.ylabel("Mean predictive entropy")
plt.title("Model Uncertainty Across Blur Severity")
plt.grid(True)
plt.tight_layout()
plt.savefig(
    f"{output_dir}/mean_entropy_by_condition.png"
)
plt.close()

# -------------------------
# 5. Mean token NLL plot
# -------------------------

plt.figure(figsize=(7, 5))
plt.plot(
    signal_summary["condition"],
    signal_summary["mean_token_nll"],
    marker="o"
)
plt.xlabel("Blur condition")
plt.ylabel("Mean token NLL")
plt.title("Token NLL Across Blur Severity")
plt.grid(True)
plt.tight_layout()
plt.savefig(
    f"{output_dir}/mean_nll_by_condition.png"
)
plt.close()

print("Signal analysis completed.")
print(f"Open: {output_dir}")
from datasets import load_dataset
import csv

REPO = "lmms-lab-encoder/GQA"
CONFIG = "val_balanced_instructions"
SPLIT = "val"
REVISION = "a6e72d6"

NUMBER_OF_CANDIDATES = 40
RANDOM_SEED = 42

print("Loading GQA instructions...")

dataset = load_dataset(
    REPO,
    CONFIG,
    split=SPLIT,
    revision=REVISION,
    streaming=True
)

# Shuffle reproducibly so we do not simply take the first rows
dataset = dataset.shuffle(
    seed=RANDOM_SEED,
    buffer_size=10000
)

selected = []
seen_image_ids = set()

for sample in dataset:

    image_id = sample["imageId"]

    # Skip if we already selected a question from this image
    if image_id in seen_image_ids:
        continue

    selected.append({
        "image_id": image_id,
        "question_id": sample["id"],
        "question": sample["question"],
        "ground_truth": sample["answer"],
        "question_type": sample["types"]["semantic"],
        "split": SPLIT,
        "source": REPO,
    })

    seen_image_ids.add(image_id)

    if len(selected) == NUMBER_OF_CANDIDATES:
        break


output_file = "data/pilot/gqa_candidate_pool.csv"

with open(output_file, "w", newline="", encoding="utf-8") as file:

    fieldnames = [
        "image_id",
        "question_id",
        "question",
        "ground_truth",
        "question_type",
        "split",
        "source",
    ]

    writer = csv.DictWriter(file, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(selected)


print(f"Created {len(selected)} candidate samples.")
print(f"Unique image IDs: {len(seen_image_ids)}")
print(f"Saved to: {output_file}")
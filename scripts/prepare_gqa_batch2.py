import csv
from datasets import load_dataset

REPO = "lmms-lab-encoder/GQA"
CONFIG = "val_balanced_instructions"
SPLIT = "val"
REVISION = "a6e72d6"

BATCH1_FILE = "data/pilot/gqa_candidate_pool.csv"
OUTPUT_FILE = "data/pilot/gqa_candidate_pool_batch2.csv"

NUMBER_OF_CANDIDATES = 40

# Different seed from Batch 1
RANDOM_SEED = 123


# --------------------------------------------------
# STEP 1: Read all image IDs already used in Batch 1
# --------------------------------------------------

with open(BATCH1_FILE, newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    batch1_image_ids = {
        row["image_id"]
        for row in reader
    }


print(f"Batch 1 image IDs to exclude: {len(batch1_image_ids)}")


# --------------------------------------------------
# STEP 2: Load GQA instructions
# --------------------------------------------------

print("Loading GQA instructions for Batch 2...")

dataset = load_dataset(
    REPO,
    CONFIG,
    split=SPLIT,
    revision=REVISION,
    streaming=True
)


# Shuffle using a different reproducible seed
dataset = dataset.shuffle(
    seed=RANDOM_SEED,
    buffer_size=10000
)


# --------------------------------------------------
# STEP 3: Select 40 NEW unique images
# --------------------------------------------------

selected = []

batch2_image_ids = set()


for sample in dataset:

    image_id = sample["imageId"]

    # Do not reuse any image from Batch 1
    if image_id in batch1_image_ids:
        continue

    # Do not repeat an image inside Batch 2
    if image_id in batch2_image_ids:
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


    batch2_image_ids.add(image_id)


    if len(selected) == NUMBER_OF_CANDIDATES:
        break


# --------------------------------------------------
# STEP 4: Save Batch 2 candidate CSV
# --------------------------------------------------

fieldnames = [
    "image_id",
    "question_id",
    "question",
    "ground_truth",
    "question_type",
    "split",
    "source",
]


with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(selected)


# --------------------------------------------------
# STEP 5: Final checks
# --------------------------------------------------

overlap = batch1_image_ids.intersection(batch2_image_ids)


print()
print("Batch 2 preparation finished.")
print(f"Created Batch 2 candidates: {len(selected)}")
print(f"Unique Batch 2 image IDs: {len(batch2_image_ids)}")
print(f"Overlap with Batch 1: {len(overlap)}")
print(f"Saved to: {OUTPUT_FILE}")
import csv
from datasets import load_dataset

CANDIDATE_FILE = "data/pilot/gqa_candidate_pool_batch2.csv"
OUTPUT_DIR = "data/pilot/candidate_images_batch2"

# Read the 40 image IDs from our candidate CSV
with open(CANDIDATE_FILE, newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    wanted_ids = {row["image_id"] for row in reader}

print(f"Looking for {len(wanted_ids)} candidate images...")

# Access GQA validation images
images = load_dataset(
    "lmms-lab-encoder/GQA",
    "val_balanced_images",
    split="val",
    revision="a6e72d6",
    streaming=True
)

found = 0

for sample in images:

    image_id = sample["id"]

    if image_id not in wanted_ids:
        continue

    image = sample["image"]

    output_path = f"{OUTPUT_DIR}/{image_id}.jpg"
    image.convert("RGB").save(output_path, "JPEG")

    found += 1
    print(f"Saved {found}/40: {image_id}")

    if found == len(wanted_ids):
        break

print()
print(f"Finished. Saved {found} candidate images.")
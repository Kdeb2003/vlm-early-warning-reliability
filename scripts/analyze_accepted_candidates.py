import csv
from collections import Counter

BATCH1_FILE = "data/pilot/gqa_candidate_review_batch1.csv"
BATCH2_FILE = "data/pilot/gqa_candidate_review_batch2.csv"

accepted = []

# Read Batch 1
with open(BATCH1_FILE, newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["decision"].strip().lower() == "keep":
            row["batch"] = "batch1"
            accepted.append(row)


# Read Batch 2
with open(BATCH2_FILE, newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["decision"].strip().lower() == "keep":
            row["batch"] = "batch2"
            accepted.append(row)


print()
print("===== ACCEPTED CANDIDATE SUMMARY =====")
print()

print(f"Total accepted candidates: {len(accepted)}")

batch_counts = Counter(row["batch"] for row in accepted)

print(f"Batch 1 accepted: {batch_counts['batch1']}")
print(f"Batch 2 accepted: {batch_counts['batch2']}")

print()


# Count question types
question_types = Counter(
    row["question_type"] for row in accepted
)

print("Question type distribution:")

for question_type, count in question_types.items():
    print(f"  {question_type}: {count}")


# Check image IDs are unique
image_ids = [row["image_id"] for row in accepted]

print()
print(f"Unique image IDs: {len(set(image_ids))}")

if len(image_ids) == len(set(image_ids)):
    print("No duplicate images found.")
else:
    print("WARNING: Duplicate image IDs found!")


print()
print("===== ACCEPTED SAMPLES =====")

for number, row in enumerate(accepted, start=1):

    print()
    print(f"{number}. [{row['batch']}]")
    print(f"   Image ID: {row['image_id']}")
    print(f"   Question: {row['question']}")
    print(f"   Answer: {row['ground_truth']}")
    print(f"   Type: {row['question_type']}")
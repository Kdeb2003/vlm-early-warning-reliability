import csv
import hashlib
from pathlib import Path
from collections import Counter

REQUIRED_MANIFEST_COLUMNS = ["image_id","question_id","question","ground_truth","severity","jpeg_quality","jpeg_subsampling","jpeg_optimize","jpeg_progressive","output_image_path"]
EXPECTED_QUALITIES = {"mild": 70, "medium": 40, "severe": 15}
EXPECTED_SUBSAMPLING = 2
EXPECTED_OPTIMIZE = False
EXPECTED_PROGRESSIVE = False
EXPECTED_TOTAL_ROWS = 60
JPEG_MAGIC_BYTES = b"\xff\xd8\xff"


def parse_bool_str(value):
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"bad bool: {value!r}")


with open("data/pilot/jpeg_manifest.csv", newline="") as f:
    reader = csv.DictReader(f)
    missing = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in (reader.fieldnames or [])]
    rows = list(reader)

print("missing required columns:", missing)
print("row count == 60:", len(rows) == EXPECTED_TOTAL_ROWS)

sev_counts = Counter(row["severity"] for row in rows)
print("severity counts:", dict(sev_counts))

quality_ok = all(int(r["jpeg_quality"]) == EXPECTED_QUALITIES[r["severity"]] for r in rows)
subsampling_ok = all(int(r["jpeg_subsampling"]) == EXPECTED_SUBSAMPLING for r in rows)
optimize_ok = all(parse_bool_str(r["jpeg_optimize"]) == EXPECTED_OPTIMIZE for r in rows)
progressive_ok = all(parse_bool_str(r["jpeg_progressive"]) == EXPECTED_PROGRESSIVE for r in rows)
print("quality mapping ok:", quality_ok)
print("subsampling ok:", subsampling_ok)
print("optimize ok:", optimize_ok)
print("progressive ok:", progressive_ok)

missing_files = 0
bad_ext = 0
bad_magic = 0
sha_mismatch = 0
for r in rows:
    p = Path(r["output_image_path"])
    if not p.exists():
        missing_files += 1
        continue
    if p.suffix.lower() != ".jpg":
        bad_ext += 1
    with open(p, "rb") as imgf:
        header = imgf.read(3)
    if header != JPEG_MAGIC_BYTES:
        bad_magic += 1
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    if actual != r["output_sha256"]:
        sha_mismatch += 1

print("missing output files (all 60 output paths must resolve on FAU):", missing_files)
print("bad extension:", bad_ext)
print("bad magic bytes:", bad_magic)
print("output SHA mismatch vs manifest output_sha256:", sha_mismatch)

import csv
import hashlib
from pathlib import Path

with open("data/pilot/jpeg_manifest.csv", newline="") as f:
    rows = list(csv.DictReader(f))

sha_match_resolved = 0
sha_mismatch_resolved = 0
missing_resolved = 0

backslash = chr(92)

for r in rows:
    raw_path = r["output_image_path"]
    normalized = raw_path.replace(backslash, "/")
    p = Path(normalized)
    if not p.exists():
        missing_resolved += 1
        continue
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    if actual == r["output_sha256"]:
        sha_match_resolved += 1
    else:
        sha_mismatch_resolved += 1

print("resolved path exists + hash matches:", sha_match_resolved)
print("resolved path exists but hash differs:", sha_mismatch_resolved)
print("resolved path still missing:", missing_resolved)

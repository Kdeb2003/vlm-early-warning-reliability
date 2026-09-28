import csv
import hashlib
from pathlib import Path

with open("data/pilot/jpeg_manifest.csv", newline="") as f:
    rows = list(csv.DictReader(f))

backslash = chr(92)

bs_count = sum(
    1 for r in rows
    if backslash in r["source_image_path"] or backslash in r["output_image_path"]
)
fs_source = sum(1 for r in rows if "/" in r["source_image_path"])
fs_output = sum(1 for r in rows if "/" in r["output_image_path"])

source_missing = 0
output_missing = 0
source_sha_mismatch = 0
output_sha_mismatch = 0

seen_sources = set()

for r in rows:
    src_p = Path(r["source_image_path"])
    out_p = Path(r["output_image_path"])

    if not src_p.exists():
        source_missing += 1
    else:
        actual = hashlib.sha256(src_p.read_bytes()).hexdigest()
        if actual != r["source_sha256"]:
            source_sha_mismatch += 1
    seen_sources.add(str(src_p))

    if not out_p.exists():
        output_missing += 1
    else:
        actual = hashlib.sha256(out_p.read_bytes()).hexdigest()
        if actual != r["output_sha256"]:
            output_sha_mismatch += 1

print("manifest rows:", len(rows))
print("unique source paths:", len(seen_sources))
print("rows containing backslash (expect 0):", bs_count)
print("rows with forward slash in source_image_path (expect 60):", fs_source)
print("rows with forward slash in output_image_path (expect 60):", fs_output)
print("LITERAL source-path missing count:", source_missing)
print("LITERAL output-path missing count:", output_missing)
print("source SHA mismatch count:", source_sha_mismatch)
print("output SHA mismatch count:", output_sha_mismatch)

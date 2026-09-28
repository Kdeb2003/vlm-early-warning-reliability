import csv
import json
import math
from pathlib import Path
from collections import Counter

with open("data/pilot/jpeg_manifest.csv", newline="") as f:
    manifest_rows = list(csv.DictReader(f))

manifest_by_key = {(r["image_id"], r["question_id"], r["severity"]): r for r in manifest_rows}
manifest_conditions = set(manifest_by_key.keys())

exp_quality = {"mild": 70, "medium": 40, "severe": 15}

json_by_key = {}
sev_counts = Counter()
for sev in ["mild", "medium", "severe"]:
    for p in sorted(Path(f"results/jpeg_pilot/{sev}").glob("*.json")):
        r = json.load(open(p))
        key = (r["image_id"], r["question_id"], r["severity"])
        json_by_key[key] = r
        sev_counts[sev] += 1

result_conditions = set(json_by_key.keys())
missing = manifest_conditions - result_conditions
extra = result_conditions - manifest_conditions
dup_check = Counter()
for sev in ["mild", "medium", "severe"]:
    for p in Path(f"results/jpeg_pilot/{sev}").glob("*.json"):
        r = json.load(open(p))
        dup_check[(r["image_id"], r["question_id"], r["severity"])] += 1
duplicates = sum(1 for v in dup_check.values() if v > 1)

print("=== PHASE 8 ===")
print("mild:", sev_counts["mild"], "medium:", sev_counts["medium"], "severe:", sev_counts["severe"])
print("total JSON:", sum(sev_counts.values()))
print("missing conditions:", len(missing))
print("extra conditions:", len(extra))
print("duplicate conditions:", duplicates)

print()
print("=== PHASE 9 (manifest <-> result metadata) ===")
model_rev_mismatch = 0
corruption_mismatch = 0
quality_mismatch = 0
subsampling_mismatch = 0
optimize_mismatch = 0
progressive_mismatch = 0
imageid_mismatch = qid_mismatch = question_mismatch = gt_mismatch = severity_mismatch = 0

EXPECTED_REV = "c747f21f03e7d0792c30766310bd7d8de17eeeb3"

for key, r in json_by_key.items():
    m = manifest_by_key[key]
    if r["model_revision"] != EXPECTED_REV:
        model_rev_mismatch += 1
    if r["corruption"] != "jpeg_recompression":
        corruption_mismatch += 1
    if r["jpeg_quality"] != exp_quality[r["severity"]]:
        quality_mismatch += 1
    if r["jpeg_subsampling"] != 2:
        subsampling_mismatch += 1
    if r["jpeg_optimize"] != False:
        optimize_mismatch += 1
    if r["jpeg_progressive"] != False:
        progressive_mismatch += 1
    if r["image_id"] != m["image_id"]:
        imageid_mismatch += 1
    if r["question_id"] != m["question_id"]:
        qid_mismatch += 1
    if r["question"] != m["question"]:
        question_mismatch += 1
    if r["ground_truth"] != m["ground_truth"]:
        gt_mismatch += 1
    if r["severity"] != m["severity"]:
        severity_mismatch += 1

print("model_revision mismatches:", model_rev_mismatch)
print("corruption mismatches:", corruption_mismatch)
print("jpeg_quality mismatches:", quality_mismatch)
print("jpeg_subsampling mismatches:", subsampling_mismatch)
print("jpeg_optimize mismatches:", optimize_mismatch)
print("jpeg_progressive mismatches:", progressive_mismatch)
print("image_id mismatches:", imageid_mismatch)
print("question_id mismatches:", qid_mismatch)
print("question mismatches:", question_mismatch)
print("ground_truth mismatches:", gt_mismatch)
print("severity mismatches:", severity_mismatch)

print()
print("=== PHASE 10 (model/methodology validation) ===")
required_metrics = ["mean_generated_token_probability", "min_generated_token_probability",
                     "mean_predictive_entropy", "max_predictive_entropy", "mean_token_nll",
                     "num_non_special_answer_tokens"]
missing_metric_fields = 0
nan_count = 0
inf_count = 0
bad_prob = 0
bad_entropy = 0
bad_nll = 0
zero_nonspecial = 0

for r in json_by_key.values():
    for f in required_metrics:
        if f not in r:
            missing_metric_fields += 1
    vals = [r.get("mean_generated_token_probability"), r.get("min_generated_token_probability"),
            r.get("mean_predictive_entropy"), r.get("max_predictive_entropy"), r.get("mean_token_nll")]
    for v in vals:
        if isinstance(v, float) and math.isnan(v):
            nan_count += 1
        if isinstance(v, float) and math.isinf(v):
            inf_count += 1
    if not (0 <= r["mean_generated_token_probability"] <= 1):
        bad_prob += 1
    if not (0 <= r["min_generated_token_probability"] <= 1):
        bad_prob += 1
    if not (math.isfinite(r["mean_predictive_entropy"]) and r["mean_predictive_entropy"] >= 0):
        bad_entropy += 1
    if not (math.isfinite(r["max_predictive_entropy"]) and r["max_predictive_entropy"] >= 0):
        bad_entropy += 1
    if not (math.isfinite(r["mean_token_nll"]) and r["mean_token_nll"] >= 0):
        bad_nll += 1
    if r["num_non_special_answer_tokens"] <= 0:
        zero_nonspecial += 1

print("missing metric fields:", missing_metric_fields)
print("NaN:", nan_count)
print("Inf:", inf_count)
print("invalid probability:", bad_prob)
print("invalid entropy:", bad_entropy)
print("invalid NLL:", bad_nll)
print("zero non-special-token count:", zero_nonspecial)

print()
print("=== PHASE 12 (summary.csv <-> JSON) ===")
with open("results/jpeg_pilot/summary.csv", newline="") as f:
    summary_rows = list(csv.DictReader(f))

fields_str = ["image_id", "question_id", "question", "ground_truth", "corruption", "severity", "generated_answer"]
fields_num = ["jpeg_quality", "jpeg_subsampling", "mean_generated_token_probability", "min_generated_token_probability",
              "mean_predictive_entropy", "max_predictive_entropy", "mean_token_nll"]
fields_bool = ["jpeg_optimize", "jpeg_progressive"]
fields_int = ["num_generated_steps", "num_non_special_answer_tokens"]

matched = 0
mismatches = 0
for row in summary_rows:
    key = (row["image_id"], row["question_id"], row["severity"])
    if key not in json_by_key:
        mismatches += 1
        continue
    r = json_by_key[key]
    ok = True
    for f in fields_str:
        if row[f] != str(r[f]):
            ok = False
    for f in fields_num:
        if abs(float(row[f]) - float(r[f])) > 1e-9:
            ok = False
    for f in fields_bool:
        if row[f] != str(r[f]):
            ok = False
    for f in fields_int:
        if int(row[f]) != int(r[f]):
            ok = False
    if ok:
        matched += 1
    else:
        mismatches += 1

print("summary rows:", len(summary_rows))
print("matched:", matched)
print("mismatches:", mismatches)

print()
print("=== PHASE 13 (frozen answer normalization, descriptive only) ===")
import re
import string


def normalize(s):
    s = s.lower().strip()
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\s+", " ", s).strip()
    return s


correct_by_sev = Counter()
incorrect_by_sev = Counter()
for key, r in json_by_key.items():
    norm_ans = normalize(r["generated_answer"])
    norm_gt = normalize(r["ground_truth"])
    if norm_ans == norm_gt:
        correct_by_sev[r["severity"]] += 1
    else:
        incorrect_by_sev[r["severity"]] += 1

for sev in ["mild", "medium", "severe"]:
    print(f"{sev}: correct={correct_by_sev[sev]} incorrect={incorrect_by_sev[sev]}")

print()
print("=== PHASE 14 (smoke consistency check) ===")
smoke_key = ("2353402", "0121906", "mild")
if smoke_key in json_by_key:
    r = json_by_key[smoke_key]
    print("generated_answer:", r["generated_answer"], "(expected Train)")
    print("model_revision:", r["model_revision"])
    print("mean_generated_token_probability:", r["mean_generated_token_probability"], "(expected 0.7574405074119568)")
    print("min_generated_token_probability:", r["min_generated_token_probability"], "(expected 0.7574405074119568)")
    print("mean_predictive_entropy:", r["mean_predictive_entropy"], "(expected 0.890906572341919)")
    print("max_predictive_entropy:", r["max_predictive_entropy"], "(expected 0.890906572341919)")
    print("mean_token_nll:", r["mean_token_nll"], "(expected 0.2778102827529126)")
    print("num_non_special_answer_tokens:", r["num_non_special_answer_tokens"], "(expected 1)")
else:
    print("SMOKE CONDITION NOT FOUND IN FULL RUN RESULTS")

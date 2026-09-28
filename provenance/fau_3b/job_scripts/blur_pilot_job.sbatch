#!/bin/bash
#SBATCH --job-name=blur_pilot
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --nodes=1
#SBATCH --time=01:00:00
#SBATCH --output=/home/hpc/v123be/v123be30/vlm-ewr-repo/slurm_logs/blur_pilot_%j.out
#SBATCH --error=/home/hpc/v123be/v123be30/vlm-ewr-repo/slurm_logs/blur_pilot_%j.err

set -uo pipefail

REPO="/home/hpc/v123be/v123be30/vlm-ewr-repo"
EXPECTED_HEAD="450a0fb17e0df232451ddd07eef5524ac3c66ff8"
EXPECTED_REVISION="c747f21f03e7d0792c30766310bd7d8de17eeeb3"
OUTPUT_DIR="$REPO/results/blur_pilot"
SMOKE_JSON="$OUTPUT_DIR/mild/2353402_0121906.json"
SMOKE_BACKUP_DIR="$REPO/results/blur_smoke_backup"

echo "================================================================"
echo "Gaussian-blur pilot batch job"
echo "Slurm Job ID: ${SLURM_JOB_ID:-unknown}"
echo "Node: ${SLURMD_NODENAME:-unknown}"
echo "Start (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "================================================================"

cd "$REPO" || { echo "FATAL: cannot cd to $REPO"; exit 1; }
source ~/venvs/vlm-ewr/bin/activate || { echo "FATAL: cannot activate venv"; exit 1; }
export HF_HUB_OFFLINE=1

ACTUAL_HEAD=$(git rev-parse HEAD)
echo "Git HEAD: $ACTUAL_HEAD"
if [ "$ACTUAL_HEAD" != "$EXPECTED_HEAD" ]; then
    echo "FATAL: git HEAD mismatch. Expected $EXPECTED_HEAD, got $ACTUAL_HEAD."
    exit 1
fi

if [ -e "$OUTPUT_DIR" ]; then
    echo "FATAL: $OUTPUT_DIR already exists before this job started; refusing to run into a non-empty output area."
    ls -la "$OUTPUT_DIR"
    exit 1
fi

echo ""
echo "=== PHASE A: SMOKE TEST ==="
echo "Command: python scripts/run_blur_pilot.py --image-id 2353402 --severity mild"
python scripts/run_blur_pilot.py --image-id 2353402 --severity mild
SMOKE_EXIT=$?
echo "Smoke test process exit code: $SMOKE_EXIT"
if [ "$SMOKE_EXIT" -ne 0 ]; then
    echo "FATAL: smoke test command exited non-zero ($SMOKE_EXIT). Aborting before full run."
    exit 1
fi

echo ""
echo "=== PHASE A: STRUCTURAL VALIDATION ==="
python3 - "$OUTPUT_DIR" "$SMOKE_JSON" "$EXPECTED_REVISION" <<'PYEOF'
import json, math, sys
from pathlib import Path

output_dir = Path(sys.argv[1])
smoke_json_path = Path(sys.argv[2])
expected_revision = sys.argv[3]

errors = []

if not smoke_json_path.is_file():
    errors.append(f"expected smoke JSON not found at {smoke_json_path}")
    print("\n".join(f"FAIL: {e}" for e in errors))
    sys.exit(1)

all_json_files = sorted(output_dir.rglob("*.json"))
if len(all_json_files) != 1:
    errors.append(f"expected exactly 1 JSON file under {output_dir}, found {len(all_json_files)}: {all_json_files}")

if (output_dir / "summary.csv").exists():
    errors.append("summary.csv exists after smoke mode; it must not be written in smoke mode")

for unexpected_severity in ("medium", "severe"):
    d = output_dir / unexpected_severity
    if d.exists():
        errors.append(f"unexpected severity directory created by smoke test: {d}")

with open(smoke_json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

checks = [
    ("image_id", data.get("image_id"), "2353402"),
    ("severity", data.get("severity"), "mild"),
    ("blur_radius", data.get("blur_radius"), 1),
    ("corruption", data.get("corruption"), "gaussian_blur"),
    ("model_revision", data.get("model_revision"), expected_revision),
]
for field, actual, expected in checks:
    if actual != expected:
        errors.append(f"{field}: expected {expected!r}, got {actual!r}")

six_metrics = [
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
    "num_non_special_answer_tokens",
]
for metric in six_metrics:
    if metric not in data:
        errors.append(f"missing metric: {metric}")
        continue
    value = data[metric]
    if metric == "num_non_special_answer_tokens":
        if not isinstance(value, int) or value < 1:
            errors.append(f"{metric} must be an int >= 1, got {value!r}")
    else:
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            errors.append(f"{metric} is not a finite number: {value!r}")

if errors:
    print("SMOKE VALIDATION: FAIL")
    for e in errors:
        print(f"  - {e}")
    sys.exit(1)

print("SMOKE VALIDATION: PASS")
print(f"  generated_answer = {data.get('generated_answer')!r}")
for metric in six_metrics:
    print(f"  {metric} = {data[metric]}")
sys.exit(0)
PYEOF
VALIDATE_EXIT=$?
if [ "$VALIDATE_EXIT" -ne 0 ]; then
    echo "FATAL: Phase A structural validation failed. Aborting before full run."
    exit 1
fi

echo ""
echo "=== PHASE A -> PHASE B transition: preserving smoke JSON ==="
mkdir -p "$SMOKE_BACKUP_DIR"
cp "$SMOKE_JSON" "$SMOKE_BACKUP_DIR/smoke_2353402_0121906_job${SLURM_JOB_ID}.json"
echo "Backed up smoke JSON to $SMOKE_BACKUP_DIR/smoke_2353402_0121906_job${SLURM_JOB_ID}.json"
rm -rf "$OUTPUT_DIR"
echo "Cleared $OUTPUT_DIR so the full run starts from a clean state."

echo ""
echo "=== PHASE B: FULL RUN (60 conditions) ==="
echo "Command: python scripts/run_blur_pilot.py"
python scripts/run_blur_pilot.py
FULL_EXIT=$?
echo "Full run process exit code: $FULL_EXIT"
if [ "$FULL_EXIT" -ne 0 ]; then
    echo "FATAL: full run exited non-zero ($FULL_EXIT)."
    exit 1
fi

echo ""
echo "=== PHASE C: FINAL VALIDATION ==="
python3 - "$REPO" "$OUTPUT_DIR" "$EXPECTED_REVISION" <<'PYEOF'
import csv, json, math, sys
from pathlib import Path

repo = Path(sys.argv[1])
output_dir = Path(sys.argv[2])
expected_revision = sys.argv[3]

errors = []

expected_severities = {"mild": 20, "medium": 20, "severe": 20}
manifest_path = repo / "data" / "pilot" / "blur_manifest.csv"
with open(manifest_path, "r", encoding="utf-8", newline="") as f:
    manifest_rows = list(csv.DictReader(f))
expected_keys = {(r["image_id"], r["question_id"], r["severity"]) for r in manifest_rows}

all_keys = set()
severity_counts = {"mild": 0, "medium": 0, "severe": 0}
six_metrics = [
    "mean_generated_token_probability",
    "min_generated_token_probability",
    "mean_predictive_entropy",
    "max_predictive_entropy",
    "mean_token_nll",
    "num_non_special_answer_tokens",
]

for severity in expected_severities:
    severity_dir = output_dir / severity
    json_files = sorted(severity_dir.glob("*.json")) if severity_dir.exists() else []
    severity_counts[severity] = len(json_files)
    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)
        key = (data.get("image_id"), data.get("question_id"), data.get("severity"))
        if key in all_keys:
            errors.append(f"duplicate condition JSON for {key} ({jf})")
        all_keys.add(key)
        if data.get("corruption") != "gaussian_blur":
            errors.append(f"{jf}: corruption != gaussian_blur")
        if data.get("model_revision") != expected_revision:
            errors.append(f"{jf}: model_revision mismatch: {data.get('model_revision')}")
        for metric in six_metrics:
            if metric not in data:
                errors.append(f"{jf}: missing metric {metric}")
                continue
            v = data[metric]
            if metric == "num_non_special_answer_tokens":
                if not isinstance(v, int) or v < 1:
                    errors.append(f"{jf}: {metric} invalid: {v!r}")
            else:
                if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
                    errors.append(f"{jf}: {metric} not finite: {v!r}")

total_json = sum(severity_counts.values())
if total_json != 60:
    errors.append(f"expected 60 total condition JSON files, found {total_json}: {severity_counts}")

for severity, expected_count in expected_severities.items():
    if severity_counts[severity] != expected_count:
        errors.append(f"severity {severity}: expected {expected_count} files, found {severity_counts[severity]}")

missing_keys = expected_keys - all_keys
extra_keys = all_keys - expected_keys
if missing_keys:
    errors.append(f"missing conditions: {sorted(missing_keys)}")
if extra_keys:
    errors.append(f"unexpected conditions not in manifest: {sorted(extra_keys)}")

summary_path = output_dir / "summary.csv"
summary_rows = []
if not summary_path.exists():
    errors.append("summary.csv does not exist")
else:
    with open(summary_path, "r", encoding="utf-8", newline="") as f:
        summary_rows = list(csv.DictReader(f))
    if len(summary_rows) != 60:
        errors.append(f"summary.csv has {len(summary_rows)} rows, expected 60")

if errors:
    print("FULL RUN VALIDATION: FAIL")
    for e in errors:
        print(f"  - {e}")
    sys.exit(1)

print("FULL RUN VALIDATION: PASS")
print(f"  total condition JSON files: {total_json} (mild={severity_counts['mild']}, medium={severity_counts['medium']}, severe={severity_counts['severe']})")
print(f"  summary.csv rows: {len(summary_rows)}")
sys.exit(0)
PYEOF
FINAL_VALIDATE_EXIT=$?
if [ "$FINAL_VALIDATE_EXIT" -ne 0 ]; then
    echo "FATAL: Phase C final validation failed."
    exit 1
fi

echo ""
echo "=== PHASE C: repo/workspace safety checks ==="
CLEAN_PILOT_STATUS=$(git status --porcelain -- results/clean_pilot)
if [ -n "$CLEAN_PILOT_STATUS" ]; then
    echo "FATAL: results/clean_pilot is no longer clean per git status:"
    echo "$CLEAN_PILOT_STATUS"
    exit 1
fi
echo "results/clean_pilot: unchanged (git status clean)."

if ! git diff --quiet; then
    echo "FATAL: tracked working tree has unstaged modifications:"
    git --no-pager diff --stat
    exit 1
fi
if ! git diff --cached --quiet; then
    echo "FATAL: tracked working tree has staged modifications:"
    git --no-pager diff --cached --stat
    exit 1
fi
echo "Tracked working tree: clean (no modifications to tracked files)."

echo "Untracked paths present (expected: results/blur_pilot/, slurm_logs/, results/blur_smoke_backup/ -- none committed by this job):"
git status --porcelain | grep '^??' || echo "  (none)"

echo ""
echo "================================================================"
echo "ALL PHASES COMPLETE. End (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "No commit or push was performed by this job."
echo "================================================================"

#!/bin/bash
#SBATCH --job-name=q7b_full
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --nodes=1
#SBATCH --time=01:30:00
#SBATCH --output=/home/hpc/v123be/v123be30/vlm-ewr-repo/slurm_logs/q7b_full_%j.out
#SBATCH --error=/home/hpc/v123be/v123be30/vlm-ewr-repo/slurm_logs/q7b_full_%j.err

# Qwen2.5-VL-7B controlled 260-condition run (20 clean + 4 families x 3 x 20).
# Submit from the repo root with the exact commit you intend to run:
#   sbatch --export=ALL,EXPECTED_HEAD=$(git rev-parse HEAD) slurm/qwen2_5_vl_7b_full_run.sbatch
# Safe to resubmit after an interruption: valid existing results are skipped,
# anything inconsistent stops the run (see scripts/run_qwen2_5_vl_7b.py).

set -uo pipefail

REPO="/home/hpc/v123be/v123be30/vlm-ewr-repo"
PY="/home/hpc/v123be/v123be30/venvs/vlm-ewr/bin/python"
EXPECTED_BRANCH="kushal-7b-inference"
MODEL_ID="Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION="cc594898137f460bfe9f0759e9844b3ce807cfb5"
CLEAN_MANIFEST="/home/hpc/v123be/v123be30/vlm-ewr-pilot20/data/manifest.csv"
CLEAN_IMAGE_DIR="/home/hpc/v123be/v123be30/vlm-ewr-pilot20/data"
OUTPUT_DIR="results/qwen2_5_vl_7b"

export HF_HOME="/home/atuin/v123be/v123be30/hf_cache_vlm_7b/hf_home"
export HF_HUB_CACHE="/home/atuin/v123be/v123be30/hf_cache_vlm_7b/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

echo "================================================================"
echo "Qwen2.5-VL-7B FULL 260-condition run"
echo "Date (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Hostname: $(hostname)"
echo "Slurm Job ID: ${SLURM_JOB_ID:-unknown}"
echo "Node: ${SLURMD_NODENAME:-unknown}"
echo "Model: ${MODEL_ID} @ ${MODEL_REVISION}"
echo "HF_HUB_CACHE=${HF_HUB_CACHE}  HF_HUB_OFFLINE=${HF_HUB_OFFLINE}"
echo "Output dir: ${REPO}/${OUTPUT_DIR}"
echo "================================================================"

cd "$REPO" || { echo "FATAL: cannot cd to $REPO"; exit 1; }

ACTUAL_BRANCH=$(git --no-optional-locks rev-parse --abbrev-ref HEAD)
ACTUAL_HEAD=$(git --no-optional-locks rev-parse HEAD)
echo "Git branch: $ACTUAL_BRANCH"
echo "Git HEAD: $ACTUAL_HEAD"
if [ "$ACTUAL_BRANCH" != "$EXPECTED_BRANCH" ]; then
    echo "FATAL: on branch $ACTUAL_BRANCH, expected $EXPECTED_BRANCH."
    exit 1
fi
if [ -z "${EXPECTED_HEAD:-}" ] || [ "$ACTUAL_HEAD" != "$EXPECTED_HEAD" ]; then
    echo "FATAL: EXPECTED_HEAD='${EXPECTED_HEAD:-}' does not match HEAD $ACTUAL_HEAD."
    exit 1
fi
if [ -n "$(git --no-optional-locks status --porcelain --untracked-files=no)" ]; then
    echo "FATAL: tracked modifications present; refusing to run uncommitted code."
    exit 1
fi

echo ""
echo "=== nvidia-smi ==="
nvidia-smi
echo ""
echo "=== Python / packages ==="
"$PY" -c "import sys, torch, transformers; print('python', sys.version.split()[0], sys.executable); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); print('transformers', transformers.__version__); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

echo ""
echo "=== RUN ==="
START=$(date +%s)
"$PY" scripts/run_qwen2_5_vl_7b.py \
    --clean-manifest "$CLEAN_MANIFEST" \
    --clean-image-dir "$CLEAN_IMAGE_DIR" \
    --output-dir "$OUTPUT_DIR"
RC=$?
END=$(date +%s)
echo "Runner exit code: $RC"
echo "Runner wall seconds: $((END-START))"
echo "Result JSON files: $(find "$OUTPUT_DIR" -path "$OUTPUT_DIR/preflight" -prune -o -path "$OUTPUT_DIR/run_logs" -prune -o -name '*.json' -print | wc -l)"
echo "End (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "No commit or push was performed by this job."
exit $RC

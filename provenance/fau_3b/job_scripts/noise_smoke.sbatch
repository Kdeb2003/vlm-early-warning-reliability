#!/bin/bash
#SBATCH --job-name=noise_smoke
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --output=/home/hpc/v123be/v123be30/vlm-ewr-repo/slurm_logs/noise_smoke_%j.out
#SBATCH --error=/home/hpc/v123be/v123be30/vlm-ewr-repo/slurm_logs/noise_smoke_%j.err

set -uo pipefail

REPO="/home/hpc/v123be/v123be30/vlm-ewr-repo"
EXPECTED_HEAD="5c14c5b"
OUTPUT_DIR="$REPO/results/noise_smoke_2353402_mild"

echo "================================================================"
echo "Gaussian-noise SMOKE TEST (1 condition)"
echo "Slurm Job ID: ${SLURM_JOB_ID:-unknown}"
echo "Node: ${SLURMD_NODENAME:-unknown}"
echo "Start (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "================================================================"

cd "$REPO" || { echo "FATAL: cannot cd to $REPO"; exit 1; }
source ~/venvs/vlm-ewr/bin/activate || { echo "FATAL: cannot activate venv"; exit 1; }
export HF_HUB_OFFLINE=1

ACTUAL_HEAD=$(git rev-parse --short HEAD)
echo "Git HEAD: $ACTUAL_HEAD"
if [ "$ACTUAL_HEAD" != "$EXPECTED_HEAD" ]; then
    echo "FATAL: git HEAD mismatch. Expected $EXPECTED_HEAD, got $ACTUAL_HEAD."
    exit 1
fi

if [ -e "$OUTPUT_DIR" ]; then
    echo "FATAL: $OUTPUT_DIR already exists before this job started."
    ls -la "$OUTPUT_DIR"
    exit 1
fi

echo ""
echo "=== CUDA check ==="
python3 -c "import torch; print('cuda_available', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

echo ""
echo "=== SMOKE TEST (1 condition: image_id=2353402, severity=mild) ==="
python scripts/run_noise_pilot.py --manifest data/pilot/noise_manifest.csv --output-dir results/noise_smoke_2353402_mild --image-id 2353402 --severity mild
SMOKE_EXIT=$?
echo "Smoke test process exit code: $SMOKE_EXIT"
if [ "$SMOKE_EXIT" -ne 0 ]; then
    echo "FATAL: smoke test exited non-zero ($SMOKE_EXIT)."
    exit 1
fi

echo ""
echo "================================================================"
echo "SMOKE TEST COMPLETE. End (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "No commit or push was performed by this job."
echo "================================================================"

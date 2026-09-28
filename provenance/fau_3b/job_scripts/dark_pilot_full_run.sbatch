#!/bin/bash
#SBATCH --job-name=dark_full
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --nodes=1
#SBATCH --time=01:00:00
#SBATCH --output=/home/hpc/v123be/v123be30/vlm-ewr-repo/slurm_logs/dark_full_%j.out
#SBATCH --error=/home/hpc/v123be/v123be30/vlm-ewr-repo/slurm_logs/dark_full_%j.err

set -uo pipefail

REPO="/home/hpc/v123be/v123be30/vlm-ewr-repo"
EXPECTED_HEAD="8abfb91"
EXPECTED_REVISION="c747f21f03e7d0792c30766310bd7d8de17eeeb3"
OUTPUT_DIR="$REPO/results/dark_pilot"

echo "================================================================"
echo "Darkness (brightness-reduction) FULL 60-condition pilot batch job"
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

TRACKED_DIFF=$(git diff --name-only -- scripts/run_dark_pilot.py)
if [ -n "$TRACKED_DIFF" ]; then
    echo "FATAL: scripts/run_dark_pilot.py has uncommitted modifications."
    exit 1
fi

if [ -e "$OUTPUT_DIR" ]; then
    echo "FATAL: $OUTPUT_DIR already exists before this job started; refusing to run into a non-empty output area."
    ls -la "$OUTPUT_DIR"
    exit 1
fi

echo ""
echo "=== CUDA check ==="
python3 -c "import torch; print('cuda_available', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

echo ""
echo "=== FULL RUN (60 conditions) ==="
echo "Command: python scripts/run_dark_pilot.py --manifest data/pilot/dark_manifest.csv --output-dir results/dark_pilot"
python scripts/run_dark_pilot.py --manifest data/pilot/dark_manifest.csv --output-dir results/dark_pilot
FULL_EXIT=$?
echo "Full run process exit code: $FULL_EXIT"
if [ "$FULL_EXIT" -ne 0 ]; then
    echo "FATAL: full run exited non-zero ($FULL_EXIT)."
    exit 1
fi

echo ""
echo "================================================================"
echo "RUN COMPLETE. End (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "No commit or push was performed by this job."
echo "================================================================"

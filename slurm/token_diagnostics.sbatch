#!/bin/bash
#SBATCH --job-name=token_diag
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --nodes=1
#SBATCH --time=01:30:00
#SBATCH --output=/home/hpc/v123be/v123be30/vlm-ewr-repo/slurm_logs/token_diag_%j.out
#SBATCH --error=/home/hpc/v123be/v123be30/vlm-ewr-repo/slurm_logs/token_diag_%j.err

# Token-diagnostic re-run of the frozen 260-condition pilot for ONE model per job.
# RUN_MODE is mandatory (no default) and selects the output root:
#   smoke       /home/hpc/v123be/v123be30/vlm-ewr-token-smoke/<MODEL>/  (outside the repo)
#               requires ONLY_KEYS (space-separated condition keys)
#   production  results/token_diagnostics/<MODEL>/  (all 260 conditions)
#               ONLY_KEYS must be unset/empty
# Run the matching CPU-only preflight first (see docs/token_diagnostics.md),
# then submit from the repo root with the exact commit you intend to run:
#   sbatch --export=ALL,RUN_MODE=smoke,MODEL=qwen2_5_vl_7b,EXPECTED_HEAD=$(git rev-parse HEAD),ONLY_KEYS="clean/clean/2353402_0121906 noise/mild/2384946_19834121" slurm/token_diagnostics.sbatch
#   sbatch --export=ALL,RUN_MODE=production,MODEL=qwen2_5_vl_3b,EXPECTED_HEAD=$(git rev-parse HEAD),ONLY_KEYS= slurm/token_diagnostics.sbatch
# Safe to resubmit after an interruption: valid existing results in the SAME
# root are skipped, anything inconsistent stops the run.

set -uo pipefail

REPO="/home/hpc/v123be/v123be30/vlm-ewr-repo"
PY="/home/hpc/v123be/v123be30/venvs/vlm-ewr/bin/python"
EXPECTED_BRANCH="kushal-token-diagnostics"
CLEAN_MANIFEST="/home/hpc/v123be/v123be30/vlm-ewr-pilot20/data/manifest.csv"
CLEAN_IMAGE_DIR="/home/hpc/v123be/v123be30/vlm-ewr-pilot20/data"

case "${MODEL:-}" in
    qwen2_5_vl_3b)
        # Cache used by every 3B production run (HOME default HF cache).
        export HF_HOME="/home/hpc/v123be/v123be30/.cache/huggingface"
        export HF_HUB_CACHE="/home/hpc/v123be/v123be30/.cache/huggingface/hub"
        ;;
    qwen2_5_vl_7b)
        # Cache used by the 7B production run (WORK).
        export HF_HOME="/home/atuin/v123be/v123be30/hf_cache_vlm_7b/hf_home"
        export HF_HUB_CACHE="/home/atuin/v123be/v123be30/hf_cache_vlm_7b/hub"
        ;;
    *)
        echo "FATAL: MODEL='${MODEL:-}' must be qwen2_5_vl_3b or qwen2_5_vl_7b."
        exit 1
        ;;
esac
case "${RUN_MODE:-}" in
    smoke)
        if [ -z "${ONLY_KEYS:-}" ]; then
            echo "FATAL: RUN_MODE=smoke requires ONLY_KEYS."
            exit 1
        fi
        MODE_ARGS=(--smoke)
        OUTPUT_DIR="/home/hpc/v123be/v123be30/vlm-ewr-token-smoke/${MODEL}"
        ;;
    production)
        if [ -n "${ONLY_KEYS:-}" ]; then
            echo "FATAL: RUN_MODE=production runs all 260 conditions; ONLY_KEYS must be empty (got '${ONLY_KEYS}')."
            exit 1
        fi
        MODE_ARGS=()
        OUTPUT_DIR="results/token_diagnostics/${MODEL}"
        ;;
    *)
        echo "FATAL: RUN_MODE='${RUN_MODE:-}' must be explicitly smoke or production."
        exit 1
        ;;
esac
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

echo "================================================================"
echo "Token diagnostics: ${MODEL}   RUN_MODE=${RUN_MODE}"
echo "Date (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Hostname: $(hostname)"
echo "Slurm Job ID: ${SLURM_JOB_ID:-unknown}"
echo "Node: ${SLURMD_NODENAME:-unknown}"
echo "HF_HOME=${HF_HOME}"
echo "HF_HUB_CACHE=${HF_HUB_CACHE}  HF_HUB_OFFLINE=${HF_HUB_OFFLINE}"
echo "Output root: ${OUTPUT_DIR}"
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
# Tracked-only check: historical and result files are untracked by design.
if [ -n "$(git --no-optional-locks status --porcelain --untracked-files=no)" ]; then
    echo "FATAL: tracked modifications present; refusing to run uncommitted code."
    exit 1
fi

echo ""
echo "=== nvidia-smi ==="
nvidia-smi
echo ""
echo "=== Python / packages ==="
"$PY" -c "import sys, torch, transformers, tokenizers; print('python', sys.version.split()[0], sys.executable); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); print('transformers', transformers.__version__); print('tokenizers', tokenizers.__version__); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

echo ""
echo "=== RUN ==="
ONLY_ARGS=()
for KEY in ${ONLY_KEYS:-}; do
    ONLY_ARGS+=(--only "$KEY")
done
echo "RUN_MODE=${RUN_MODE}  smoke keys: ${ONLY_KEYS:-<none; full 260-condition production run>}"
START=$(date +%s)
"$PY" scripts/run_token_diagnostics.py \
    --model "$MODEL" \
    --clean-manifest "$CLEAN_MANIFEST" \
    --clean-image-dir "$CLEAN_IMAGE_DIR" \
    "${MODE_ARGS[@]}" \
    "${ONLY_ARGS[@]}"
RC=$?
END=$(date +%s)
echo "Runner exit code: $RC"
echo "Runner wall seconds: $((END-START))"
if [ -d "$OUTPUT_DIR" ]; then
    echo "Result JSON files: $(find "$OUTPUT_DIR" -path "$OUTPUT_DIR/preflight" -prune -o -path "$OUTPUT_DIR/run_logs" -prune -o -name '*.json' -print | wc -l)"
fi
echo "End (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "No commit or push was performed by this job."
exit $RC

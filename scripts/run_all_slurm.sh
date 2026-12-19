#!/usr/bin/env bash
#SBATCH --job-name=imitac-box
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l20:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# Slurm array script for all 8 ImiTac runs (4 variants x 2 folds) on NVIDIA L20.
# Adjust --partition / --gres=gpu:l20:1 to match your cluster configuration.
#
# Run all 8:       sbatch scripts/run_all_slurm.sh
# Run one subset:  sbatch --array=0,1 scripts/run_all_slurm.sh  (e.g., act_T only)
# Local data mode: USE_LOCAL_DATA=1 sbatch scripts/run_all_slurm.sh

set -euo pipefail
mkdir -p logs

CONFIGS=(
  "configs/act_T_foldA.json"
  "configs/act_T_foldB.json"
  "configs/act_N_foldA.json"
  "configs/act_N_foldB.json"
  "configs/dp_T_foldA.json"
  "configs/dp_T_foldB.json"
  "configs/dp_N_foldA.json"
  "configs/dp_N_foldB.json"
)

CFG="${CONFIGS[$SLURM_ARRAY_TASK_ID]}"
RUN_NAME="$(basename "$CFG" .json)"
EXTRA_ARGS=""
if [[ "${USE_LOCAL_DATA:-0}" == "1" ]]; then
  EXTRA_ARGS="--local-data"
fi

echo "=== Slurm Task ${SLURM_ARRAY_TASK_ID}: ${RUN_NAME} (${CFG}) ==="
date
nvidia-smi || true

uv run --no-project \
  --with "lerobot[dataset,diffusion,training]==0.7.1" \
  --with "av>=14.0" \
  --with "datasets==5.2.0" \
  python -u scripts/train_from_config.py \
  --config "$CFG" \
  --device cuda \
  $EXTRA_ARGS

echo "=== Running offline evaluation: ${RUN_NAME} ==="
CKPT_DIR="outputs/train/${RUN_NAME}/checkpoints/last/pretrained_model"
uv run --no-project \
  --with "lerobot[dataset,diffusion]==0.7.1" \
  --with "av>=14.0" \
  --with "datasets==5.2.0" \
  --with "matplotlib" \
  python -u scripts/eval_offline.py \
  --config "$CFG" \
  --checkpoint "$CKPT_DIR" \
  --out-dir "results/${RUN_NAME}" \
  --device cuda \
  $EXTRA_ARGS

echo "=== Finished ${RUN_NAME} ==="
date

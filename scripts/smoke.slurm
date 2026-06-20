#!/usr/bin/env bash
#SBATCH --job-name=vggt-calvin-smoke
#SBATCH --partition=preempt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/3d-wam}"
DATASET_ROOT="${DATASET_ROOT:-/scratch/haoming6/calvin/dataset/task_ABC_D}"
CHECKPOINT="${CHECKPOINT:-/scratch/haoming6/ckpt/vggt_omega_1b_512.pt}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-ldp}"
cd "${PROJECT_ROOT}"
mkdir -p logs
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib-${SLURM_JOB_ID}"

python -m calvin_vggt_eval.build_videos \
  --dataset-root "${DATASET_ROOT}" \
  --output-root prepared/abc_d_validation_smoke \
  --split validation \
  --num-clips 1 \
  --overwrite

python -m calvin_vggt_eval.evaluate \
  --manifest prepared/abc_d_validation_smoke/manifest.jsonl \
  --output-root outputs/abc_d_validation_smoke \
  --vggt-root vggt-omega \
  --checkpoint "${CHECKPOINT}" \
  --num-clips 1 \
  --visualize-every 1 \
  --max-visualizations 2 \
  --save-predictions

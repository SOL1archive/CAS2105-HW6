#!/bin/bash
################################## Slurm parameters ##################################
#SBATCH --job-name=refl_only
#SBATCH --partition=suma_rtx4090
#SBATCH --qos=base_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --array=0-1
#SBATCH --output=/scratch2/thesol1/CAS2105/logs/train-logs/%A_%a.out
#SBATCH --error=/scratch2/thesol1/CAS2105/logs/train-logs/%A_%a.err
################################################################################

set -euo pipefail

cd /scratch2/thesol1/CAS2105
source .venv/bin/activate

MATH_REFLECTION_DATASET_PATH="${MATH_REFLECTION_DATASET_PATH:-/scratch2/thesol1/CAS2105/dataset/math_with_reflection}"

case "${SLURM_ARRAY_TASK_ID:-0}" in
  0)
    SCRIPT="job-scripts/train_high_reflection_only.sh"
    ;;
  1)
    SCRIPT="job-scripts/train_low_reflection_only.sh"
    ;;
  *)
    echo "Unexpected SLURM_ARRAY_TASK_ID: ${SLURM_ARRAY_TASK_ID}"
    exit 1
    ;;
esac

echo "Using reflection dataset: ${MATH_REFLECTION_DATASET_PATH}"
MATH_REFLECTION_DATASET_PATH="${MATH_REFLECTION_DATASET_PATH}" bash "${SCRIPT}"

#!/bin/bash
################################## Slurm parameters ##################################
#SBATCH --job-name=eval_high_base
#SBATCH --partition=base_suma_rtx3090
#SBATCH --qos=base_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch2/thesol1/CAS2105/logs/eval-logs/%j.out
#SBATCH --error=/scratch2/thesol1/CAS2105/logs/eval-logs/%j.err
################################################################################

set -e

echo "========================================================"
echo "Starting Evaluation Job: Complex Baseline"
echo "========================================================"

cd /scratch2/thesol1/CAS2105
source .venv/bin/activate
mkdir -p logs/eval-logs

RUN_TAG="${SLURM_JOB_ID:-manual_$(date +%Y%m%d_%H%M%S)}"

# Evaluation
python -m src.train.train_utils \
    --ckpt_path ./models/llama/complex_high_baseline_math \
    --output_path ./eval_results/llama/complex_high_baseline/${RUN_TAG} \
    --metrics_save_path ./eval_results/llama/complex_high_baseline/${RUN_TAG}/metrics.json \
    --num_samples 400

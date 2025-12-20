#!/bin/bash
################################## Slurm parameters ##################################
#SBATCH --job-name=eval_high_refl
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
echo "Starting Evaluation Job: Complex Reflection"
echo "========================================================"

cd /scratch2/thesol1/CAS2105
source .venv/bin/activate
mkdir -p logs/eval-logs

# Evaluation
python -m src.train.train_utils \
    --ckpt_path ./models/llama/complex_high_refl_pipeline_reflection \
    --output_path ./eval_results/llama/complex_high_refl_pipeline_reflection \
    --num_samples 400

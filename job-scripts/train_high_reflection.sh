#!/bin/bash
################################## Slurm 옵션 ##################################
#SBATCH --job-name=high_refl
#SBATCH --partition=suma_rtx4090
#SBATCH --qos=base_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch2/thesol1/CAS2105/logs/train-logs/%j.out
#SBATCH --error=/scratch2/thesol1/CAS2105/logs/train-logs/%j.err
################################################################################

set -e  # Exit immediately if a command exits with a non-zero status.

echo "========================================================"
echo "Starting Training Job: Openness High + Reflection"
echo "========================================================"

cd /scratch2/thesol1/CAS2105
source .venv/bin/activate

# Data Preparation
python -m src.data.make_data \
    --math_dataset_path ./dataset/math \
    --personality_dataset_path ./dataset/personality \
    --personality_trait_type openness \
    --personality_trait_level high

# Training
python -m src.train.train \
    --do_math_train True \
    --do_personality_train False \
    --personality_trait_type openness \
    --personality_trait_level high \
    --make_reflection_type_prompt True \
    --output_path ./models/llama/openness_high_reflection \
    --num_epochs 1 \
    --run_name openness_high_reflection

# Evaluation
python -m src.train.train_utils \
    --ckpt_path ./models/llama/openness_high_reflection \
    --output_path ./eval_results/llama/openness_high_reflection \
    --num_samples 400

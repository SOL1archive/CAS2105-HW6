#!/bin/bash
################################## Slurm 옵션 ##################################
#SBATCH --job-name=high_base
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
echo "Starting Training Job: Openness High Baseline"
echo "========================================================"

cd /scratch2/thesol1/CAS2105
source .venv/bin/activate

# Data Preparation
python -m src.data.make_data \
    --math_dataset_path ./dataset/math \
    --personality_dataset_path ./dataset/personality \
    --math_dataset_path ./dataset/math_high \
    --personality_dataset_path ./dataset/personality_high \
    --personality_trait_type openness=high neuroticism=high extraversion=high agreeableness=high conscientiousness=high

# Training
python -m src.train.train \
    --math_original_dataset_path ./dataset/math_high \
    --personality_original_dataset_path ./dataset/personality_high \
    --do_math_train True \
    --do_personality_train True \
    --personality_trait_type openness=high neuroticism=high extraversion=high agreeableness=high conscientiousness=high \
    --make_reflection_type_prompt False \
    --output_path ./models/llama/complex_high_baseline \
    --num_epochs 1 \
    --run_name complex_high_baseline

# Evaluation
python -m src.train.train_utils \
    --ckpt_path ./models/llama/complex_high_baseline_math \
    --output_path ./eval_results/llama/complex_high_baseline \
    --num_samples 400

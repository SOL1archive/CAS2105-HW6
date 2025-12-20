#!/bin/bash
################################## Slurm parameters ##################################
#SBATCH --job-name=refl_pipe
#SBATCH --partition=suma_rtx4090
#SBATCH --qos=base_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=/scratch2/thesol1/CAS2105/logs/train-logs/%j.out
#SBATCH --error=/scratch2/thesol1/CAS2105/logs/train-logs/%j.err
################################################################################

set -e

echo "========================================================"
echo "Starting REFLECTION PIPELINE (COMPLEX TRAITS)"
echo "========================================================"

cd /scratch2/thesol1/CAS2105
source .venv/bin/activate

# Use a distinct run name for this experiment
RUN_NAME="complex_high_refl_pipeline"
OUTPUT_BASE="./models/llama/${RUN_NAME}"


# Data Preparation
python -m src.data.make_data \
    --math_dataset_path ./dataset/math_high \
    --personality_dataset_path ./dataset/personality_high \
    --personality_trait_type openness=high neuroticism=high extraversion=high agreeableness=high conscientiousness=high

# 1. Plain SFT (Math Training)
echo ">>> Step 1: Plain SFT (Math Training)"
# Note: personality_trait_type is now a dict in config default. 
# We remove CLI overrides to use that default.
python -m src.train.train \
    --math_original_dataset_path ./dataset/math_high \
    --personality_original_dataset_path ./dataset/personality_high \
    --do_math_train True \
    --do_personality_train True \
    --personality_trait_type openness=high neuroticism=high extraversion=high agreeableness=high conscientiousness=high \
    --output_path ${OUTPUT_BASE}_sft \
    --num_epochs 1 \
    --run_name ${RUN_NAME}_sft

# 2. Generation of Reflection Data
echo ">>> Step 2: Generating Reflection Data"
# This script uses the model from Step 1 (Plain SFT)
# We pass the full path to the model directory (since train.py appends _math)
python -m src.data.generate_reflection_data \
    --output_path ${OUTPUT_BASE}_sft_math \
    --personality_trait_type openness=high neuroticism=high extraversion=high agreeableness=high conscientiousness=high \
    --bf16 True

# Path where generation script saves data. 
# Based on default math_dataset_path='/scratch2/thesol1/CAS2105/dataset/math'
# It saves to '/scratch2/thesol1/CAS2105/dataset/math_with_reflection'
GENERATED_DATA_PATH="/scratch2/thesol1/CAS2105/dataset/math_with_reflection_high"

# 3. Math Reflection Training
echo ">>> Step 3: Math Reflection Training"
python -m src.train.train \
    --model_ckpt ${OUTPUT_BASE}_sft_math \
    --personality_original_dataset_path ./dataset/personality_high \
    --do_personality_train False \
    --do_math_train True \
    --make_reflection_type_prompt True \
    --personality_trait_type openness=high neuroticism=high extraversion=high agreeableness=high conscientiousness=high \
    --math_original_dataset_path ${GENERATED_DATA_PATH} \
    --output_path ${OUTPUT_BASE}_reflection \
    --num_epochs 1 \
    --save_steps 500 \
    --run_name ${RUN_NAME}_math_reflection

echo ">>> Pipeline Completed Successfully"

#!/bin/bash
################################## Slurm 옵션 ##################################
#SBATCH --job-name=aligning
#SBATCH --partition=suma_rtx4090
#SBATCH --qos=base_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch2/thesol1/CAS2105/logs/train-logs/%j.out
#SBATCH --error=/scratch2/thesol1/CAS2105/logs/train-logs/%j.err
################################################################################

echo "========================================================"
echo "Starting Training Job Task"
echo "========================================================"

cd /scratch2/thesol1/CAS2105
source .venv/bin/activate
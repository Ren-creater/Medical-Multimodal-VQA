#!/bin/bash
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --mail-user=zr523
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
#SBATCH --time=24:00:00

source /vol/bitbucket/zr523/miniconda3/etc/profile.d/conda.sh
conda activate med_vqa

export HF_HOME=/vol/bitbucket/zr523/.hf_cache
export HUGGINGFACE_HUB_CACHE=/vol/bitbucket/zr523/.hf_cache
mkdir -p /vol/bitbucket/zr523/.hf_cache

cd /vol/bitbucket/zr523/Medical-Multimodal-VQA

# Create log dir
mkdir -p logs checkpoints/stage1 checkpoints/stage2

# Stage 1: Medical alignment (ROCO)
python train_stage1.py \
    --output_dir checkpoints/stage1 \
    --epochs 3 \
    --batch_size 4 \
    --grad_accum 4 \
    --lr 2e-4

# Stage 2: VQA instruction tuning
python train_stage2.py \
    --stage1_checkpoint checkpoints/stage1/best \
    --output_dir checkpoints/stage2 \
    --epochs 5 \
    --batch_size 4 \
    --grad_accum 2 \
    --lr 1e-4 \
    --patience 2

# Evaluation
python evaluate.py \
    --checkpoint_dir checkpoints/stage2/best \
    --stage 2 \
    --output_file results.json
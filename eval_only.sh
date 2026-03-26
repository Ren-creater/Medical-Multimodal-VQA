#!/bin/bash
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --mail-user=zr523
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
#SBATCH --time=4:00:00

source /vol/bitbucket/zr523/miniconda3/etc/profile.d/conda.sh
conda activate med_vqa

export HF_HOME=/vol/bitbucket/zr523/.hf_cache
export HUGGINGFACE_HUB_CACHE=/vol/bitbucket/zr523/.hf_cache

cd /vol/bitbucket/zr523/Medical-Multimodal-VQA

python evaluate.py \
    --checkpoint_dir checkpoints/stage2/best \
    --stage 2 \
    --output_file results.json

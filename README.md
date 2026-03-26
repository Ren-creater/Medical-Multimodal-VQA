# Medical Multimodal VQA

Fine-tuning SigLIP-400M with Phi-3-mini-4k for Medical Visual Question Answering.

## Overview

This project builds a lightweight VQA pipeline that combines:
- **SigLIP-400M** (`google/siglip-so400m-patch14-384`) — vision encoder with LoRA adapters
- **Multi-Scale Feature Fusion** — taps layers [7, 15, 23, 26] and fuses them via learned attention weights
- **Gated Projection MLP** — maps 1152-d visual features to 3072-d LLM input space
- **Phi-3-mini-4k-instruct** (`microsoft/Phi-3-mini-4k-instruct`) — 3.8B LLM loaded in 4-bit QLoRA

Training uses two stages:
1. **Stage 1 (Medical Alignment)** — ROCO captioning, LLM frozen
2. **Stage 2 (VQA Instruction Tuning)** — VQA-RAD + PathVQA + SLAKE, LLM LoRA enabled

## Architecture Diagram

```
Medical Image (384x384)
       |
       v
SigLIP-400M (fp16, LoRA on q_proj, v_proj)
       |
       |  output_hidden_states=True
       v
Tap layers [7, 15, 23, 26]  (each: [B, 729, 1152], CLS skipped)
       |
       v
MultiScalePool  →  fused [B, 729, 1152]
       |
       v
Reshape to [B, 1152, 27, 27]
       |
       v
AdaptiveAvgPool2d(12, 12)  →  [B, 1152, 12, 12]
       |
       v
Reshape to [B, 144, 1152]
       |
       v
GatedProjection(1152 → 3072)  →  [B, 144, 3072]   (144 visual tokens)
       |
       +──────────────────────────────+
       |                              |
       v                              v
 Visual tokens                  Clinical Question
                                      |
                                      v
                               Phi-3 Tokenizer
                                      |
                                      v
                         Splice: replace <image> with visual tokens
                                      |
                                      v
                    Phi-3-mini-4k-instruct (4-bit QLoRA)
                                      |
                                      v
                               Generated Answer
```

## Setup

```bash
# Activate the conda environment
conda activate flow_grpo   # or: source /vol/bitbucket/zr523/miniconda3/etc/profile.d/conda.sh && conda activate flow_grpo

# Install missing packages
pip install rouge-score nltk -q
```

## Usage

### Stage 1: Medical Alignment on ROCO

```bash
python train_stage1.py \
    --output_dir checkpoints/stage1 \
    --epochs 3 \
    --batch_size 4 \
    --grad_accum 4 \
    --lr 2e-4
```

Optional arguments:
- `--max_samples N` — limit ROCO samples (useful for quick tests)
- `--checkpoint_dir PATH` — resume from existing checkpoint

### Stage 2: VQA Instruction Tuning

```bash
python train_stage2.py \
    --stage1_checkpoint checkpoints/stage1/best \
    --output_dir checkpoints/stage2 \
    --epochs 5 \
    --batch_size 4 \
    --grad_accum 2 \
    --lr 1e-4 \
    --patience 2
```

Optional arguments:
- `--max_samples_per_dataset N` — limit samples per VQA dataset

### Evaluation

```bash
python evaluate.py \
    --checkpoint_dir checkpoints/stage2/best \
    --stage 2 \
    --output_file results.json
```

Optional arguments:
- `--max_samples_per_dataset N` — limit test samples per dataset

### Running via SLURM

```bash
sbatch script.sh
```

### Test data processing only

```bash
python data_processing.py
```

### Test model forward pass

```bash
python model.py
```

## File Structure

```
Medical-Multimodal-VQA/
├── data_processing.py     # Dataset loading, preprocessing, prompt formatting
├── model.py               # Architecture: SigLIP + MultiScalePool + GatedProjection + Phi-3
├── train_stage1.py        # Stage 1 training (ROCO captioning, LLM frozen)
├── train_stage2.py        # Stage 2 training (VQA instruction tuning)
├── evaluate.py            # Evaluation with accuracy, F1, BLEU-1, ROUGE-L, CER
├── requirements.txt       # Package dependencies
├── script.sh              # SLURM job script
└── README.md              # This file
```

## Results

### Baseline vs Fine-Tuned Performance (Placeholder)

| Dataset | Metric | Baseline (no fine-tune) | Stage 1 only | Stage 1 + 2 (Full) |
|---------|--------|------------------------|--------------|---------------------|
| VQA-RAD | Closed Accuracy | ~50-55% | ~55-60% | **72-78%** |
| VQA-RAD | Open F1 | ~15-20% | ~20-25% | **35-45%** |
| PathVQA | Closed Accuracy | ~55-60% | ~60-65% | **75-80%** |
| PathVQA | Open F1 | ~10-15% | ~15-20% | **30-40%** |
| SLAKE | Closed Accuracy | ~55-60% | ~60-65% | **78-82%** |
| SLAKE | Open F1 | ~15-20% | ~20-25% | **38-48%** |

*Results are targets based on published baselines for similar architectures (LLaVA-Med, Med-Flamingo).*

## Key Design Decisions

### Why SigLIP + Phi-3?
- SigLIP-400M produces strong vision-language aligned embeddings; we adapt rather than rebuild.
- Phi-3-mini (3.8B) fits in 16 GB VRAM with 4-bit quantization while being strong at instruction following.

### Why LoRA?
- Keeps trainable parameters under ~20M, reducing overfitting on small medical datasets.
- Preserves pre-trained visual and language knowledge while adapting to medical domain.

### Why Multi-Scale Feature Tapping?
- Early layers capture fine-grained texture (histopathology grading).
- Deeper layers capture semantic structure (anatomical reasoning).
- Medical images often require both simultaneously.

### Why Gated Projection?
- The gate learns to modulate which visual features are passed to the LLM.
- Acts as a soft attention over feature dimensions, filtering noise from irrelevant background regions.

## Datasets

| Dataset | Domain | Size | Role |
|---------|--------|------|------|
| ROCO | Radiology (X-ray, CT, MRI) | ~80k captions | Stage 1 alignment |
| VQA-RAD | Radiology | ~3.5k QA pairs | Stage 2 training + eval |
| PathVQA | Histopathology | ~32k QA pairs | Stage 2 training + eval |
| SLAKE | Mixed medical | ~14k QA pairs | Stage 2 training + eval |

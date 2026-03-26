"""
train_stage2.py
Stage 2: VQA Instruction Tuning — train SigLIP LoRA + projection + LLM LoRA
on combined VQA datasets (VQA-RAD, PathVQA, SLAKE).
"""

import os
import argparse
import math

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from data_processing import (
    get_stage2_dataloader,
    format_vqa_prompt,
    IMAGE_TOKEN,
)
from model import MedicalVQAModel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 1e-6,
):
    """Cosine decay with linear warmup and min_lr floor."""

    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        base_lr = 1.0  # scheduler returns multiplier
        return max(min_lr_ratio / base_lr, cosine_decay)

    return LambdaLR(optimizer, lr_lambda)


def tokenize_vqa_batch(tokenizer, questions, answers, max_length=256):
    """
    Tokenize a batch of VQA question-answer pairs.
    Returns input_ids, attention_mask, labels (prompt tokens masked with -100).
    Per-sample prompt masking because prompt lengths vary with question text.
    """
    prompts = [format_vqa_prompt(q) for q in questions]
    full_texts = [p + a + tokenizer.eos_token for p, a in zip(prompts, answers)]

    # Compute per-sample prompt lengths (may differ)
    prompt_lengths = [
        len(tokenizer(p, add_special_tokens=True)["input_ids"])
        for p in prompts
    ]

    enc = tokenizer(
        full_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    labels = enc["input_ids"].clone()
    for i, plen in enumerate(prompt_lengths):
        labels[i, :plen] = -100  # mask prompt tokens
    # Also mask padding tokens
    labels[enc["attention_mask"] == 0] = -100
    return enc["input_ids"], enc["attention_mask"], labels


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # ---------------------------------------------------------------------- #
    # Model
    # ---------------------------------------------------------------------- #
    print("\nInitialising model (Stage 2)...")
    model = MedicalVQAModel(
        stage=2,
        load_in_4bit=True,
        vision_lora_r=16,
        vision_lora_alpha=32,
        llm_lora_r=16,
        llm_lora_alpha=32,
        stage1_checkpoint=args.stage1_checkpoint,
    )

    # Move non-LLM components to device
    model.vision_model = model.vision_model.to(device)
    model.multi_scale_pool = model.multi_scale_pool.to(device)
    model.visual_projection = model.visual_projection.to(device)

    # ---------------------------------------------------------------------- #
    # Data
    # ---------------------------------------------------------------------- #
    print("\nLoading VQA datasets...")
    train_loader = get_stage2_dataloader(
        split="train",
        max_samples_per_dataset=args.max_samples_per_dataset,
        batch_size=args.batch_size,
        num_workers=2,
        shuffle=True,
    )
    val_loader = get_stage2_dataloader(
        split="test",
        max_samples_per_dataset=(
            args.max_samples_per_dataset // 5 if args.max_samples_per_dataset else None
        ),
        batch_size=args.batch_size,
        num_workers=2,
        shuffle=False,
    )
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # ---------------------------------------------------------------------- #
    # Optimiser — trainable params (vision LoRA + projection + LLM LoRA)
    # ---------------------------------------------------------------------- #
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Optimising {sum(p.numel() for p in trainable_params):,} parameters.")

    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(f"Total optimiser steps: {total_steps}, warmup: {warmup_steps}")

    # ---------------------------------------------------------------------- #
    # Training loop with early stopping
    # ---------------------------------------------------------------------- #
    global_step = 0
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.vision_model.train()
        model.multi_scale_pool.train()
        model.visual_projection.train()
        model.llm.train()

        epoch_loss = 0.0
        optimizer.zero_grad()

        for batch_idx, batch in enumerate(train_loader):
            pixel_values = batch["pixel_values"].to(device)
            questions = batch["questions"]
            answers = batch["answers"]

            # Tokenise
            input_ids, attention_mask, labels = tokenize_vqa_batch(
                model.tokenizer, questions, answers, max_length=256
            )

            # Forward
            outputs = model.forward(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs["loss"]

            if loss is None:
                continue

            # Scale for gradient accumulation
            loss = loss / args.grad_accum
            loss.backward()

            epoch_loss += loss.item() * args.grad_accum

            # Gradient accumulation step
            if (batch_idx + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 100 == 0:
                    avg_loss = epoch_loss / (batch_idx + 1)
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"[Epoch {epoch}/{args.epochs}] "
                        f"Step {global_step} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"LR: {lr_now:.2e}"
                    )

        # Handle leftover gradient accumulation
        remaining = len(train_loader) % args.grad_accum
        if remaining != 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        avg_train_loss = epoch_loss / len(train_loader)
        print(f"\nEpoch {epoch} | Avg train loss: {avg_train_loss:.4f}")

        # ------------------------------------------------------------------ #
        # Validation
        # ------------------------------------------------------------------ #
        val_loss = evaluate(model, val_loader, device)
        print(f"Epoch {epoch} | Val loss: {val_loss:.4f}")

        # Save epoch checkpoint
        ckpt_path = os.path.join(args.output_dir, f"epoch_{epoch}")
        model.save_checkpoint(ckpt_path)
        print(f"Checkpoint saved: {ckpt_path}")

        # Early stopping / best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_path = os.path.join(args.output_dir, "best")
            model.save_checkpoint(best_path)
            print(f"  → New best val loss: {best_val_loss:.4f} (saved to {best_path})")
        else:
            patience_counter += 1
            print(f"  No improvement. Patience: {patience_counter}/{args.patience}")
            if patience_counter >= args.patience:
                print(f"\nEarly stopping triggered after {epoch} epochs.")
                break

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    print(f"Best checkpoint: {os.path.join(args.output_dir, 'best')}")


@torch.no_grad()
def evaluate(model, loader, device):
    """Compute average loss on the given loader."""
    model.vision_model.eval()
    model.multi_scale_pool.eval()
    model.visual_projection.eval()
    model.llm.eval()

    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        pixel_values = batch["pixel_values"].to(device)
        questions = batch["questions"]
        answers = batch["answers"]

        input_ids, attention_mask, labels = tokenize_vqa_batch(
            model.tokenizer, questions, answers, max_length=256
        )

        outputs = model.forward(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss = outputs["loss"]
        if loss is not None:
            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Stage 2: VQA instruction tuning")
    parser.add_argument(
        "--stage1_checkpoint", type=str, required=True,
        help="Path to Stage-1 checkpoint directory"
    )
    parser.add_argument("--output_dir", type=str, default="checkpoints/stage2")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--max_samples_per_dataset", type=int, default=None,
                        help="Max samples per VQA dataset (None = all)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print("Stage 2 Training Arguments:")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    train(args)

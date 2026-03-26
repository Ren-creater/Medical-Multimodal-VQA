"""
train_stage1.py
Stage 1: Medical Alignment — train SigLIP LoRA + GatedProjection on ROCO captions.
LLM is frozen throughout.
"""

import os
import argparse
import math
import time

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from data_processing import (
    get_stage1_dataloader,
    format_caption_prompt,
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
    min_lr_ratio: float = 0.0,
):
    """Cosine decay with linear warmup."""

    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(min_lr_ratio, cosine_decay)

    return LambdaLR(optimizer, lr_lambda)


def tokenize_captioning_batch(tokenizer, captions, max_length=384):
    """
    Tokenize a batch of captions for Stage 1 captioning training.
    Returns input_ids, attention_mask, labels (prompt tokens masked with -100).
    """
    prompt = format_caption_prompt()
    full_texts = [prompt + cap + tokenizer.eos_token for cap in captions]

    # Compute prompt token length (for masking).
    # Use add_special_tokens=True to match how full_texts is tokenized,
    # so prompt_len accounts for BOS if the tokenizer adds one.
    prompt_tokens = tokenizer(prompt, add_special_tokens=True)
    prompt_len = len(prompt_tokens["input_ids"])

    enc = tokenizer(
        full_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    labels = enc["input_ids"].clone()
    labels[:, :prompt_len] = -100  # mask prompt tokens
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
    print("\nInitialising model (Stage 1)...")
    model = MedicalVQAModel(
        stage=1,
        load_in_4bit=True,
        vision_lora_r=16,
        vision_lora_alpha=32,
    )

    # Move non-LLM components to device
    model.vision_model = model.vision_model.to(device)
    model.multi_scale_pool = model.multi_scale_pool.to(device)
    model.visual_projection = model.visual_projection.to(device)

    # ---------------------------------------------------------------------- #
    # Data
    # ---------------------------------------------------------------------- #
    print("\nLoading ROCO dataset...")
    train_loader = get_stage1_dataloader(
        split="train",
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        num_workers=2,
        shuffle=True,
    )
    val_loader = get_stage1_dataloader(
        split="validation",
        max_samples=args.max_samples // 10 if args.max_samples else None,
        batch_size=args.batch_size,
        num_workers=2,
        shuffle=False,
    )
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # ---------------------------------------------------------------------- #
    # Optimiser — only trainable params (vision LoRA + projection)
    # ---------------------------------------------------------------------- #
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Optimising {sum(p.numel() for p in trainable_params):,} parameters.")

    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(f"Total optimiser steps: {total_steps}, warmup: {warmup_steps}")

    # ---------------------------------------------------------------------- #
    # Training loop
    # ---------------------------------------------------------------------- #
    global_step = 0
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.vision_model.train()
        model.multi_scale_pool.train()
        model.visual_projection.train()
        # LLM stays in eval/frozen mode
        model.llm.eval()

        epoch_loss = 0.0
        optimizer.zero_grad()

        for batch_idx, batch in enumerate(train_loader):
            pixel_values = batch["pixel_values"].to(device)  # [B, 3, 384, 384]
            captions = batch["captions"]

            # Tokenise
            input_ids, attention_mask, labels = tokenize_captioning_batch(
                model.tokenizer, captions, max_length=384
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

            # Debug first batch to diagnose NaN
            if batch_idx == 0 and epoch == 1:
                valid_lbl = (labels != -100).sum().item()
                total_lbl = labels.numel()
                print(
                    f"DEBUG batch0: valid_label_tokens={valid_lbl}/{total_lbl}, "
                    f"loss={loss.item():.4f}, "
                    f"logits_nan={outputs['logits'].isnan().any().item()}"
                )

            # Skip NaN loss (e.g. from all-masked labels) to protect parameters
            if torch.isnan(loss):
                optimizer.zero_grad()
                if batch_idx < 5:
                    print(f"WARNING: NaN loss at batch {batch_idx}, skipping.")
                continue

            # Scale loss for gradient accumulation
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

        # Final accumulation step for leftover gradients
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

        # Save checkpoint
        ckpt_path = os.path.join(args.output_dir, f"epoch_{epoch}")
        model.save_checkpoint(ckpt_path)
        print(f"Checkpoint saved: {ckpt_path}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(args.output_dir, "best")
            model.save_checkpoint(best_path)
            print(f"  → New best val loss: {best_val_loss:.4f} (saved to {best_path})")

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
        captions = batch["captions"]

        input_ids, attention_mask, labels = tokenize_captioning_batch(
            model.tokenizer, captions, max_length=384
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
    parser = argparse.ArgumentParser(description="Stage 1: Medical alignment on ROCO")
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                        help="Path to existing checkpoint to resume from")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Max samples from ROCO (None = all)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--output_dir", type=str, default="checkpoints/stage1")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print("Stage 1 Training Arguments:")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    train(args)

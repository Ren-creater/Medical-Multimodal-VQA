"""
model.py
Medical Multimodal VQA — Model architecture.

Architecture:
  SigLIP-400M (vision encoder, LoRA on q_proj/v_proj)
  → MultiScalePool (fuses layers [7,15,23,26])
  → GatedProjection (1152 → 3072)
  → spatial adaptive_avg_pool2d → 144 visual tokens
  → Phi-3-mini-4k-instruct (4-bit QLoRA, stage 2 only)
"""

import os
import math
from functools import cached_property
from typing import List, Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import (
    SiglipVisionModel,
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

# ---------------------------------------------------------------------------
# Compatibility patch: Phi-3's cached modeling code uses DynamicCache attributes
# that were removed in transformers >= 4.38. Patch them back in.
# ---------------------------------------------------------------------------
from transformers.cache_utils import DynamicCache as _DynamicCache
if not hasattr(_DynamicCache, 'seen_tokens'):
    _DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())
if not hasattr(_DynamicCache, 'get_usable_length'):
    _DynamicCache.get_usable_length = lambda self, new_seq_len, layer_idx=0: self.get_seq_length(layer_idx)
if not hasattr(_DynamicCache, 'get_max_length'):
    _DynamicCache.get_max_length = lambda self: None  # DynamicCache is unbounded
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    PeftModel,
    prepare_model_for_kbit_training,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
IMAGE_TOKEN = "<image>"
SIGLIP_MODEL_ID = "google/siglip-so400m-patch14-384"
PHI3_MODEL_ID = "microsoft/Phi-3-mini-4k-instruct"
SIGLIP_HIDDEN_DIM = 1152
PHI3_HIDDEN_DIM = 3072
MULTISCALE_LAYER_INDICES = [7, 15, 23, 26]
SPATIAL_GRID = 12          # 12×12 = 144 visual tokens


# ---------------------------------------------------------------------------
# MultiScalePool
# ---------------------------------------------------------------------------

class MultiScalePool(nn.Module):
    """
    Fuses features from multiple transformer layers via learned attention weights.

    Input:  list of num_layers tensors, each [B, seq_len, hidden_dim]
    Output: [B, seq_len, hidden_dim]
    """

    def __init__(self, hidden_dim: int, num_layers: int = 4):
        super().__init__()
        self.attn_weights = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, layer_outputs: List[torch.Tensor]) -> torch.Tensor:
        # layer_outputs: list of [B, seq_len, D]
        stacked = torch.stack(layer_outputs, dim=1).to(dtype=torch.float32)  # [B, num_layers, seq_len, D]
        weights = self.attn_weights(stacked)              # [B, num_layers, seq_len, 1]
        weights = weights.softmax(dim=1)                  # softmax over layer dim
        fused = (stacked * weights).sum(dim=1)            # [B, seq_len, D]
        return fused


# ---------------------------------------------------------------------------
# GatedProjection
# ---------------------------------------------------------------------------

class GatedProjection(nn.Module):
    """
    Projects visual features from SIGLIP_HIDDEN_DIM to PHI3_HIDDEN_DIM
    using a gated MLP: output = proj(x) * gate(x)
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x) * self.gate(x)


# ---------------------------------------------------------------------------
# MedicalVQAModel
# ---------------------------------------------------------------------------

class MedicalVQAModel(nn.Module):
    """
    Full Medical VQA model combining SigLIP vision encoder and Phi-3-mini LLM.

    Stage 1: LLM frozen, train SigLIP LoRA + projection
    Stage 2: LLM LoRA + SigLIP LoRA + projection (all trainable)
    """

    def __init__(
        self,
        stage: int = 1,
        load_in_4bit: bool = True,
        vision_lora_r: int = 16,
        vision_lora_alpha: int = 32,
        llm_lora_r: int = 16,
        llm_lora_alpha: int = 32,
        stage1_checkpoint: Optional[str] = None,
    ):
        super().__init__()
        self.stage = stage

        # ------------------------------------------------------------------ #
        # 1. Vision encoder — SigLIP in fp16 with LoRA
        # ------------------------------------------------------------------ #
        print(f"Loading SigLIP vision encoder: {SIGLIP_MODEL_ID}")
        self.vision_model = SiglipVisionModel.from_pretrained(
            SIGLIP_MODEL_ID,
            torch_dtype=torch.bfloat16,
        )

        vision_lora_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=vision_lora_r,
            lora_alpha=vision_lora_alpha,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
        )
        self.vision_model = get_peft_model(self.vision_model, vision_lora_cfg)
        print("SigLIP LoRA applied.")

        # ------------------------------------------------------------------ #
        # 2. Multi-scale pooling + gated projection
        # ------------------------------------------------------------------ #
        self.multi_scale_pool = MultiScalePool(
            hidden_dim=SIGLIP_HIDDEN_DIM,
            num_layers=len(MULTISCALE_LAYER_INDICES),
        )
        self.visual_projection = GatedProjection(
            in_dim=SIGLIP_HIDDEN_DIM,
            out_dim=PHI3_HIDDEN_DIM,
        )
        # Keep projection in fp32 for numerical stability; cast inputs as needed
        # (will be upcast to fp16 in forward where needed)

        # ------------------------------------------------------------------ #
        # 3. LLM — Phi-3-mini-4k-instruct
        # ------------------------------------------------------------------ #
        print(f"Loading tokenizer: {PHI3_MODEL_ID}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            PHI3_MODEL_ID,
            trust_remote_code=True,
        )
        # Add image token if not present
        if IMAGE_TOKEN not in self.tokenizer.get_vocab():
            self.tokenizer.add_tokens([IMAGE_TOKEN], special_tokens=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"Loading Phi-3 LLM: {PHI3_MODEL_ID} (4-bit={load_in_4bit})")
        if load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            self.llm = AutoModelForCausalLM.from_pretrained(
                PHI3_MODEL_ID,
                quantization_config=bnb_config,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                device_map="auto",
                attn_implementation="eager",
            )
        else:
            self.llm = AutoModelForCausalLM.from_pretrained(
                PHI3_MODEL_ID,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                device_map="auto",
                attn_implementation="eager",
            )

        # Resize embeddings to account for new <image> token
        self.llm.resize_token_embeddings(len(self.tokenizer))

        # ------------------------------------------------------------------ #
        # 4. Stage-specific setup
        # ------------------------------------------------------------------ #
        if stage == 1:
            # Freeze all LLM parameters
            for param in self.llm.parameters():
                param.requires_grad = False
            print("Stage 1: LLM frozen.")

        elif stage == 2:
            # Prepare 4-bit model for k-bit training
            if load_in_4bit:
                self.llm = prepare_model_for_kbit_training(
                    self.llm, use_gradient_checkpointing=True
                )

            llm_lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=llm_lora_r,
                lora_alpha=llm_lora_alpha,
                target_modules=["qkv_proj", "o_proj"],
                lora_dropout=0.1,
                bias="none",
            )
            self.llm = get_peft_model(self.llm, llm_lora_cfg)
            print("Stage 2: LLM LoRA applied.")

            # Load Stage-1 projection weights if provided
            if stage1_checkpoint is not None:
                print(f"Loading Stage-1 checkpoint from: {stage1_checkpoint}")
                self.load_checkpoint(stage1_checkpoint)

        self.print_trainable_params()

    # ---------------------------------------------------------------------- #
    # Properties
    # ---------------------------------------------------------------------- #

    @cached_property
    def image_token_id(self) -> int:
        """Token ID for the <image> special token."""
        token_id = self.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        return token_id

    # ---------------------------------------------------------------------- #
    # Visual feature extraction
    # ---------------------------------------------------------------------- #

    def get_visual_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Run SigLIP encoder, tap intermediate layers, multi-scale pool,
        spatial downsample to SPATIAL_GRID×SPATIAL_GRID, and project.

        Args:
            pixel_values: [B, 3, 384, 384]

        Returns:
            visual_tokens: [B, SPATIAL_GRID^2, PHI3_HIDDEN_DIM]
        """
        pixel_values = pixel_values.to(dtype=torch.bfloat16)

        # Run SigLIP with all hidden states.
        # Call base_model (LoraModel) directly to avoid PeftModelForFeatureExtraction.forward()
        # injecting `input_ids=None` which SiglipVisionModel doesn't accept.
        outputs = self.vision_model.base_model(
            pixel_values=pixel_values,
            output_hidden_states=True,
        )

        # hidden_states[0] = embedding layer output, [1..N] = transformer layers
        # SigLIP has NO CLS token — all positions are patch tokens [B, 729, D]
        layer_features = []
        hidden_states = outputs.hidden_states  # tuple of (N+1) tensors [B, seq, D]
        for layer_idx in MULTISCALE_LAYER_INDICES:
            # hidden_states[layer_idx + 1] to index transformer output at layer_idx
            feat = hidden_states[layer_idx + 1]  # [B, 729, 1152]
            layer_features.append(feat)

        # Multi-scale fusion
        fused = self.multi_scale_pool(layer_features)  # [B, 729, 1152]

        # Spatial downsampling: reshape to grid, pool, reshape back
        B, seq_len, D = fused.shape
        grid_h = grid_w = int(math.sqrt(seq_len))  # 27×27 = 729

        # [B, 729, D] → [B, D, 27, 27]
        spatial = fused.permute(0, 2, 1).reshape(B, D, grid_h, grid_w)
        spatial = spatial.to(dtype=torch.float32)  # pool needs fp32

        # Adaptive avg pool to SPATIAL_GRID × SPATIAL_GRID
        pooled = F.adaptive_avg_pool2d(spatial, (SPATIAL_GRID, SPATIAL_GRID))
        # [B, D, 12, 12] → [B, 144, D]
        pooled = pooled.reshape(B, D, SPATIAL_GRID * SPATIAL_GRID).permute(0, 2, 1)

        # GatedProjection: [B, 144, 1152] → [B, 144, 3072]
        pooled = pooled.to(dtype=torch.float32)
        visual_tokens = self.visual_projection(pooled)   # [B, 144, 3072]
        visual_tokens = visual_tokens.to(dtype=torch.bfloat16)
        return visual_tokens

    # ---------------------------------------------------------------------- #
    # Token splicing
    # ---------------------------------------------------------------------- #

    def _splice_visual_tokens(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor,
        visual_tokens: torch.Tensor,
        labels: Optional[torch.LongTensor] = None,
    ):
        """
        Replace each <image> token in input_ids with the corresponding
        visual_tokens sequence (144 tokens each).

        Handles per-sample replacement and pads to max_len in the batch.

        Args:
            input_ids:      [B, seq_len]
            attention_mask: [B, seq_len]
            visual_tokens:  [B, 144, PHI3_HIDDEN_DIM]
            labels:         [B, seq_len] or None

        Returns:
            inputs_embeds:  [B, max_new_len, PHI3_HIDDEN_DIM]
            new_attention_mask: [B, max_new_len]
            new_labels:     [B, max_new_len] or None
        """
        B = input_ids.shape[0]
        embed_fn = self.llm.get_input_embeddings()
        num_visual_tokens = visual_tokens.shape[1]  # 144
        device = visual_tokens.device
        dtype = visual_tokens.dtype
        pad_token_id = self.tokenizer.pad_token_id or 0

        # Pre-compute per-sample sequences
        all_embeds = []
        all_mask = []
        all_labels = []

        for i in range(B):
            ids_i = input_ids[i]       # [seq_len]
            mask_i = attention_mask[i] # [seq_len]
            lbl_i = labels[i] if labels is not None else None

            # Find position of <image> token
            image_positions = (ids_i == self.image_token_id).nonzero(as_tuple=False)

            if len(image_positions) == 0:
                # No image token: just embed text
                embeds_i = embed_fn(ids_i).to(dtype=dtype)
                all_embeds.append(embeds_i)
                all_mask.append(mask_i.float())
                if lbl_i is not None:
                    all_labels.append(lbl_i)
                continue

            # Replace first <image> token occurrence with visual_tokens[i]
            img_pos = image_positions[0].item()

            # Text before image token
            before_ids = ids_i[:img_pos]
            after_ids = ids_i[img_pos + 1:]
            before_mask = mask_i[:img_pos]
            after_mask = mask_i[img_pos + 1:]

            before_embeds = embed_fn(before_ids).to(dtype=dtype)
            after_embeds = embed_fn(after_ids).to(dtype=dtype)
            vis_embeds = visual_tokens[i]  # [144, D]

            # Combine
            embeds_i = torch.cat([before_embeds, vis_embeds, after_embeds], dim=0)

            # Attention mask: 1 for visual tokens
            vis_mask = torch.ones(num_visual_tokens, device=device, dtype=torch.float)
            mask_i_new = torch.cat([before_mask.float(), vis_mask, after_mask.float()], dim=0)

            all_embeds.append(embeds_i)
            all_mask.append(mask_i_new)

            if lbl_i is not None:
                before_lbl = lbl_i[:img_pos]
                after_lbl = lbl_i[img_pos + 1:]
                # Visual tokens get label -100 (no supervision on image tokens)
                vis_lbl = torch.full((num_visual_tokens,), -100, device=device, dtype=torch.long)
                lbl_i_new = torch.cat([before_lbl, vis_lbl, after_lbl], dim=0)
                all_labels.append(lbl_i_new)

        # Pad to max length in batch
        max_len = max(e.shape[0] for e in all_embeds)
        hidden_dim = all_embeds[0].shape[1]

        padded_embeds = torch.zeros(B, max_len, hidden_dim, device=device, dtype=dtype)
        padded_mask = torch.zeros(B, max_len, device=device, dtype=torch.long)
        padded_labels = (
            torch.full((B, max_len), -100, device=device, dtype=torch.long)
            if labels is not None
            else None
        )

        for i in range(B):
            seq_len_i = all_embeds[i].shape[0]
            # Left-align (or right-align — we left-align for simplicity)
            padded_embeds[i, :seq_len_i] = all_embeds[i]
            padded_mask[i, :seq_len_i] = all_mask[i].long()
            if padded_labels is not None:
                padded_labels[i, :seq_len_i] = all_labels[i]

        return padded_embeds, padded_mask, padded_labels

    # ---------------------------------------------------------------------- #
    # Forward pass
    # ---------------------------------------------------------------------- #

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor,
        labels: Optional[torch.LongTensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            pixel_values:   [B, 3, 384, 384]
            input_ids:      [B, seq_len]   (contains <image> token)
            attention_mask: [B, seq_len]
            labels:         [B, seq_len]   (-100 for tokens to ignore)

        Returns:
            dict with 'loss' (if labels provided) and 'logits'
        """
        device = pixel_values.device

        # 1. Get visual tokens: [B, 144, 3072]
        visual_tokens = self.get_visual_features(pixel_values)

        # 2. Move input tensors to correct device
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        if labels is not None:
            labels = labels.to(device)

        # 3. Splice visual tokens into text embeddings
        inputs_embeds, new_attention_mask, new_labels = self._splice_visual_tokens(
            input_ids, attention_mask, visual_tokens, labels
        )

        # 4. Forward through LLM
        # use_cache=False avoids DynamicCache API mismatches between the pinned
        # Phi-3 modeling code and the installed transformers version.
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=new_attention_mask,
            labels=new_labels,
            return_dict=True,
            use_cache=False,
        )

        return {"loss": outputs.loss, "logits": outputs.logits}

    # ---------------------------------------------------------------------- #
    # Generation
    # ---------------------------------------------------------------------- #

    @torch.no_grad()
    def generate(
        self,
        pixel_values: torch.Tensor,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.1,
    ) -> str:
        """
        Generate an answer for a single image + prompt.

        Args:
            pixel_values: [1, 3, 384, 384] or [3, 384, 384]
            prompt:       string with <image> token
            max_new_tokens: maximum tokens to generate
            temperature:  sampling temperature (<=0 → greedy)

        Returns:
            generated text string (decoded, stripped)
        """
        if pixel_values.dim() == 3:
            pixel_values = pixel_values.unsqueeze(0)  # [1, 3, 384, 384]

        device = next(self.parameters()).device
        pixel_values = pixel_values.to(device)

        # Get visual tokens
        visual_tokens = self.get_visual_features(pixel_values)  # [1, 144, 3072]

        # Tokenize prompt
        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=True,
            padding=False,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        # Splice visual tokens
        inputs_embeds, new_attention_mask, _ = self._splice_visual_tokens(
            input_ids, attention_mask, visual_tokens, labels=None
        )

        # Manual decode loop — avoids transformers generate() + Phi-3
        # prepare_inputs_for_generation incompatibility with inputs_embeds
        # in transformers >= 4.38.
        #
        # Step 0: full prompt forward with inputs_embeds to get KV cache + first logits.
        # Steps 1+: forward with single new token ID + growing KV cache.
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id or eos_id
        generated_ids = []
        past_key_values = None

        # Step 0: process the full prompt
        out = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=new_attention_mask,
            use_cache=True,
            return_dict=True,
            past_key_values=past_key_values,
        )
        past_key_values = out.past_key_values
        next_token_logits = out.logits[:, -1, :]  # [1, vocab]

        for _ in range(max_new_tokens):
            # Sample / greedy
            if temperature > 0.0:
                probs = torch.softmax(next_token_logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)  # [1, 1]
            else:
                next_id = next_token_logits.argmax(dim=-1, keepdim=True)  # [1, 1]

            token_id = next_id[0, 0].item()
            if token_id == eos_id:
                break
            generated_ids.append(token_id)

            # Extend attention mask by 1
            ext_mask = torch.ones(
                new_attention_mask.shape[0], 1,
                device=new_attention_mask.device, dtype=new_attention_mask.dtype
            )
            new_attention_mask = torch.cat([new_attention_mask, ext_mask], dim=1)

            # Forward with new token
            out = self.llm(
                input_ids=next_id,
                attention_mask=new_attention_mask,
                use_cache=True,
                return_dict=True,
                past_key_values=past_key_values,
            )
            past_key_values = out.past_key_values
            next_token_logits = out.logits[:, -1, :]

        decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return decoded.strip()

    # ---------------------------------------------------------------------- #
    # Checkpoint save/load
    # ---------------------------------------------------------------------- #

    def save_checkpoint(self, path: str):
        """
        Save model components to `path/`:
          vision_lora/      — SigLIP LoRA adapters
          projection.pt     — multi_scale_pool + visual_projection state_dict
          llm_lora/         — Phi-3 LoRA adapters (stage 2 only)
        """
        os.makedirs(path, exist_ok=True)

        # Vision LoRA
        vision_lora_path = os.path.join(path, "vision_lora")
        self.vision_model.save_pretrained(vision_lora_path)
        print(f"Saved vision LoRA to: {vision_lora_path}")

        # Projection weights
        projection_path = os.path.join(path, "projection.pt")
        torch.save(
            {
                "multi_scale_pool": self.multi_scale_pool.state_dict(),
                "visual_projection": self.visual_projection.state_dict(),
            },
            projection_path,
        )
        print(f"Saved projection to: {projection_path}")

        # LLM LoRA (stage 2 only)
        if self.stage == 2 and hasattr(self.llm, "save_pretrained"):
            llm_lora_path = os.path.join(path, "llm_lora")
            try:
                self.llm.save_pretrained(llm_lora_path)
                print(f"Saved LLM LoRA to: {llm_lora_path}")
            except Exception as e:
                print(f"Warning: Could not save LLM LoRA: {e}")

        # Tokenizer
        self.tokenizer.save_pretrained(path)
        print(f"Checkpoint saved to: {path}")

    def load_checkpoint(self, path: str):
        """
        Load model components from `path/`.
        Loads whatever components are present.
        """
        # Projection weights (always present)
        projection_path = os.path.join(path, "projection.pt")
        if os.path.exists(projection_path):
            state = torch.load(projection_path, map_location="cpu")
            self.multi_scale_pool.load_state_dict(state["multi_scale_pool"])
            self.visual_projection.load_state_dict(state["visual_projection"])
            print(f"Loaded projection from: {projection_path}")

        # Vision LoRA
        vision_lora_path = os.path.join(path, "vision_lora")
        if os.path.exists(vision_lora_path):
            try:
                from peft import PeftModel
                # The vision_model is already a PeftModel; load adapter weights
                self.vision_model.load_adapter(vision_lora_path, adapter_name="default")
                print(f"Loaded vision LoRA from: {vision_lora_path}")
            except Exception as e:
                print(f"Warning: Could not load vision LoRA: {e}")

        # LLM LoRA (stage 2)
        llm_lora_path = os.path.join(path, "llm_lora")
        if os.path.exists(llm_lora_path) and self.stage == 2:
            try:
                self.llm.load_adapter(llm_lora_path, adapter_name="default")
                print(f"Loaded LLM LoRA from: {llm_lora_path}")
            except Exception as e:
                print(f"Warning: Could not load LLM LoRA: {e}")

    # ---------------------------------------------------------------------- #
    # Utility
    # ---------------------------------------------------------------------- #

    def print_trainable_params(self):
        """Print trainable and total parameter counts."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(
            f"Trainable params: {trainable:,} / {total:,} "
            f"({100 * trainable / max(total, 1):.2f}%)"
        )


# ---------------------------------------------------------------------------
# Quick-test block
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("Testing model.py (Stage 1 instantiation)")
    print("=" * 60)

    model = MedicalVQAModel(
        stage=1,
        load_in_4bit=True,
        vision_lora_r=16,
        vision_lora_alpha=32,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # vision_model and projection are on CPU/device; LLM uses device_map="auto"

    # Move vision + projection to device
    model.vision_model = model.vision_model.to(device)
    model.multi_scale_pool = model.multi_scale_pool.to(device)
    model.visual_projection = model.visual_projection.to(device)

    print(f"\nRunning forward pass on device: {device}")

    # Dummy batch
    B = 2
    pixel_values = torch.randn(B, 3, 384, 384, device=device)
    prompt = "<|user|>\n<image>\nDescribe this medical image in detail.<|end|>\n<|assistant|>\n"
    caption = "A chest X-ray showing normal lung fields."

    full_text = [prompt + caption + model.tokenizer.eos_token] * B
    enc = model.tokenizer(
        full_text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128,
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    labels = enc["input_ids"].clone()
    prompt_len = len(model.tokenizer(prompt, add_special_tokens=False)["input_ids"])
    labels[:, :prompt_len] = -100

    with torch.no_grad():
        out = model.forward(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

    print(f"Loss: {out['loss']}")
    print(f"Logits shape: {out['logits'].shape}")
    print("\nForward pass succeeded.")

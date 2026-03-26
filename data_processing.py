"""
data_processing.py
Medical Multimodal VQA — Data loading and preprocessing pipeline.
"""

import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from transformers import SiglipImageProcessor

# Optional imports handled gracefully
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False
    print("Warning: albumentations not found. Augmentation disabled.")

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("Warning: opencv not found. CLAHE disabled.")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
IMAGE_TOKEN = "<image>"
SIGLIP_MODEL_ID = "google/siglip-so400m-patch14-384"


# ---------------------------------------------------------------------------
# Prompt formatting
# ---------------------------------------------------------------------------

def format_vqa_prompt(question: str) -> str:
    """Return Phi-3 formatted VQA prompt with image token."""
    return f"<|user|>\n{IMAGE_TOKEN}\n{question}<|end|>\n<|assistant|>\n"


def format_caption_prompt() -> str:
    """Return Phi-3 formatted captioning prompt with image token."""
    return f"<|user|>\n{IMAGE_TOKEN}\nDescribe this medical image in detail.<|end|>\n<|assistant|>\n"


# ---------------------------------------------------------------------------
# Image preprocessor
# ---------------------------------------------------------------------------

class MedicalImagePreprocessor:
    """
    Preprocessing pipeline for medical images:
    1. CLAHE on the L channel in LAB space (for RGB images)
    2. Optional augmentation (training only)
    3. SiglipImageProcessor for final normalization and resizing to 384×384
    """

    def __init__(self, training: bool = False):
        self.training = training
        self.siglip_processor = SiglipImageProcessor.from_pretrained(SIGLIP_MODEL_ID)

        if training and HAS_ALBUMENTATIONS:
            self.augment = A.Compose([
                A.Rotate(limit=15, p=0.5),
                A.HorizontalFlip(p=0.3),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            ])
        else:
            self.augment = None

    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """Apply CLAHE to the L channel of the image in LAB colour space."""
        if not HAS_CV2:
            return image
        # Ensure uint8
        if image.dtype != np.uint8:
            image = (np.clip(image, 0, 1) * 255).astype(np.uint8)

        if image.ndim == 2 or image.shape[2] == 1:
            # Grayscale — apply CLAHE directly
            gray = image if image.ndim == 2 else image[:, :, 0]
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            # Convert back to 3-channel RGB
            enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
            return enhanced_rgb
        else:
            # RGB — convert to LAB, apply CLAHE to L channel, convert back
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l_enhanced = clahe.apply(l_channel)
            lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
            rgb_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
            return rgb_enhanced

    def __call__(self, image):
        """
        Process a PIL Image or numpy array.
        Returns a torch tensor of shape [3, 384, 384].
        """
        # Handle None or missing images
        if image is None:
            image = Image.new("RGB", (384, 384), (0, 0, 0))

        # Convert to numpy RGB uint8
        if isinstance(image, Image.Image):
            image = image.convert("RGB")
            image_np = np.array(image)
        else:
            image_np = np.array(image)
            if image_np.ndim == 2:
                image_np = np.stack([image_np] * 3, axis=-1)
            elif image_np.ndim >= 3 and image_np.shape[2] == 4:
                image_np = image_np[:, :, :3]

        # Ensure uint8
        if image_np.dtype != np.uint8:
            if image_np.max() <= 1.0:
                image_np = (image_np * 255).astype(np.uint8)
            else:
                image_np = image_np.astype(np.uint8)

        # 1. CLAHE
        image_np = self.apply_clahe(image_np)

        # 2. Augmentation (training only)
        if self.augment is not None:
            augmented = self.augment(image=image_np)
            image_np = augmented["image"]

        # 3. SigLIP processor: resize to 384×384 and normalise
        pil_image = Image.fromarray(image_np)
        processed = self.siglip_processor(images=pil_image, return_tensors="pt")
        pixel_values = processed["pixel_values"][0]  # [3, 384, 384]
        return pixel_values


# ---------------------------------------------------------------------------
# ROCO Dataset (Stage 1 — captioning)
# ---------------------------------------------------------------------------

class ROCODataset(Dataset):
    """
    Loads eltorio/ROCO-radiology from HuggingFace datasets.
    Each item: {pixel_values: Tensor[3,384,384], caption: str}
    """

    def __init__(self, split: str = "train", max_samples: int = None):
        from datasets import load_dataset
        ds_split = "train" if split == "train" else "validation"
        # ROCO has train/validation/test
        if split == "test":
            ds_split = "test"
        try:
            self.dataset = load_dataset("eltorio/ROCO-radiology", split=ds_split)
        except Exception as e:
            print(f"Warning: Could not load ROCO with split '{ds_split}': {e}")
            # Fall back to train split
            self.dataset = load_dataset("eltorio/ROCO-radiology", split="train")

        if max_samples is not None:
            self.dataset = self.dataset.select(range(min(max_samples, len(self.dataset))))

        self.preprocessor = MedicalImagePreprocessor(training=(split == "train"))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        # Image column may be 'image' or 'Image'
        image = item.get("image") or item.get("Image") or item.get("img")
        if image is None:
            # Try to find any PIL/path column
            for k, v in item.items():
                if isinstance(v, Image.Image):
                    image = v
                    break
        caption = item.get("caption") or item.get("Caption") or item.get("text") or ""

        pixel_values = self.preprocessor(image)
        return {"pixel_values": pixel_values, "caption": str(caption)}


# ---------------------------------------------------------------------------
# VQA-RAD Dataset
# ---------------------------------------------------------------------------

class VQARADDataset(Dataset):
    """
    Loads flaviagiammarino/vqa-rad from HuggingFace datasets.
    Each item: {pixel_values, question, answer, answer_type, dataset}
    """

    def __init__(self, split: str = "train", max_samples: int = None):
        from datasets import load_dataset
        ds_split = "train" if split == "train" else "test"
        self.dataset = load_dataset("flaviagiammarino/vqa-rad", split=ds_split)

        if max_samples is not None:
            self.dataset = self.dataset.select(range(min(max_samples, len(self.dataset))))

        self.preprocessor = MedicalImagePreprocessor(training=(split == "train"))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        image = item.get("image") or item.get("img")
        question = str(item.get("question", ""))
        answer = str(item.get("answer", ""))
        answer_type = str(item.get("answer_type", "OPEN")).upper()

        pixel_values = self.preprocessor(image)
        return {
            "pixel_values": pixel_values,
            "question": question,
            "answer": answer,
            "answer_type": answer_type,
            "dataset": "vqa-rad",
        }


# ---------------------------------------------------------------------------
# PathVQA Dataset
# ---------------------------------------------------------------------------

class PathVQADataset(Dataset):
    """
    Loads flaviagiammarino/path-vqa from HuggingFace datasets.
    Infers answer_type: CLOSED if answer in {yes, no}, else OPEN.
    Each item: {pixel_values, question, answer, answer_type, dataset}
    """

    CLOSED_ANSWERS = {"yes", "no"}

    def __init__(self, split: str = "train", max_samples: int = None):
        from datasets import load_dataset
        # path-vqa has train/validation/test
        if split == "val":
            ds_split = "validation"
        elif split == "test":
            ds_split = "test"
        else:
            ds_split = "train"

        self.dataset = load_dataset("flaviagiammarino/path-vqa", split=ds_split)

        if max_samples is not None:
            self.dataset = self.dataset.select(range(min(max_samples, len(self.dataset))))

        self.preprocessor = MedicalImagePreprocessor(training=(split == "train"))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        image = item.get("image") or item.get("img")
        question = str(item.get("question", ""))
        answer = str(item.get("answer", ""))
        answer_lower = answer.strip().lower()
        answer_type = "CLOSED" if answer_lower in self.CLOSED_ANSWERS else "OPEN"

        pixel_values = self.preprocessor(image)
        return {
            "pixel_values": pixel_values,
            "question": question,
            "answer": answer,
            "answer_type": answer_type,
            "dataset": "path-vqa",
        }


# ---------------------------------------------------------------------------
# SLAKE Dataset
# ---------------------------------------------------------------------------

class SLAKEDataset(Dataset):
    """
    Loads SLAKE (English subset) from HuggingFace.
    Tries mdwiratathya/SLAKE-en first, then BoKelvin/SLAKE with English filter.
    Each item: {pixel_values, question, answer, answer_type, dataset}
    """

    def __init__(self, split: str = "train", max_samples: int = None):
        from datasets import load_dataset

        ds_split = split if split in ("train", "test", "validation") else "train"

        self.dataset = None
        # Try primary source
        try:
            self.dataset = load_dataset("mdwiratathya/SLAKE-en", split=ds_split)
            print(f"Loaded SLAKE from mdwiratathya/SLAKE-en ({ds_split})")
        except Exception as e:
            print(f"Could not load mdwiratathya/SLAKE-en: {e}")

        # Fall back to BoKelvin/SLAKE with English filter
        if self.dataset is None:
            try:
                raw = load_dataset("BoKelvin/SLAKE", split=ds_split)
                # Filter to English questions
                self.dataset = raw.filter(
                    lambda x: str(x.get("q_lang", "en")).lower() == "en"
                )
                print(f"Loaded SLAKE from BoKelvin/SLAKE (English subset, {ds_split})")
            except Exception as e2:
                print(f"Could not load BoKelvin/SLAKE either: {e2}")
                self.dataset = None

        if self.dataset is None:
            print("Warning: SLAKE dataset could not be loaded. SLAKEDataset will be empty.")
            self.dataset = []

        if max_samples is not None and len(self.dataset) > 0:
            if hasattr(self.dataset, "select"):
                self.dataset = self.dataset.select(range(min(max_samples, len(self.dataset))))
            else:
                self.dataset = self.dataset[:max_samples]

        self.preprocessor = MedicalImagePreprocessor(training=(split == "train"))

    def __len__(self):
        return len(self.dataset) if self.dataset is not None else 0

    def __getitem__(self, idx):
        item = self.dataset[idx]
        image = item.get("image") or item.get("img") or item.get("Image")
        question = str(item.get("question", item.get("Question", "")))
        answer = str(item.get("answer", item.get("Answer", "")))
        # answer_type may be explicit or inferred
        answer_type = str(item.get("answer_type", item.get("answer_types", "OPEN"))).upper()
        if answer_type not in ("OPEN", "CLOSED"):
            answer_lower = answer.strip().lower()
            answer_type = "CLOSED" if answer_lower in ("yes", "no") else "OPEN"

        pixel_values = self.preprocessor(image)
        return {
            "pixel_values": pixel_values,
            "question": question,
            "answer": answer,
            "answer_type": answer_type,
            "dataset": "slake",
        }


# ---------------------------------------------------------------------------
# Combined VQA Dataset
# ---------------------------------------------------------------------------

class CombinedVQADataset(Dataset):
    """
    Concatenates VQA-RAD, PathVQA, and SLAKE datasets.
    """

    def __init__(
        self,
        split: str = "train",
        use_vqa_rad: bool = True,
        use_path_vqa: bool = True,
        use_slake: bool = True,
        max_samples_per_dataset: int = None,
    ):
        datasets = []
        if use_vqa_rad:
            try:
                ds = VQARADDataset(split=split, max_samples=max_samples_per_dataset)
                datasets.append(ds)
                print(f"VQA-RAD {split}: {len(ds)} samples")
            except Exception as e:
                print(f"Warning: Could not load VQA-RAD: {e}")

        if use_path_vqa:
            try:
                ds = PathVQADataset(split=split, max_samples=max_samples_per_dataset)
                datasets.append(ds)
                print(f"PathVQA {split}: {len(ds)} samples")
            except Exception as e:
                print(f"Warning: Could not load PathVQA: {e}")

        if use_slake:
            try:
                ds = SLAKEDataset(split=split, max_samples=max_samples_per_dataset)
                if len(ds) > 0:
                    datasets.append(ds)
                    print(f"SLAKE {split}: {len(ds)} samples")
            except Exception as e:
                print(f"Warning: Could not load SLAKE: {e}")

        if not datasets:
            raise RuntimeError("No VQA datasets could be loaded.")

        self.dataset = ConcatDataset(datasets)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


# ---------------------------------------------------------------------------
# Collate functions
# ---------------------------------------------------------------------------

def collate_vqa(batch):
    """
    Collate a batch of VQA items.
    pixel_values: stacked tensor [B, 3, 384, 384]
    questions, answers, answer_types, datasets: lists of strings
    """
    pixel_values = torch.stack([item["pixel_values"] for item in batch], dim=0)
    questions = [item["question"] for item in batch]
    answers = [item["answer"] for item in batch]
    answer_types = [item["answer_type"] for item in batch]
    datasets = [item["dataset"] for item in batch]
    return {
        "pixel_values": pixel_values,
        "questions": questions,
        "answers": answers,
        "answer_types": answer_types,
        "datasets": datasets,
    }


def collate_roco(batch):
    """
    Collate a batch of ROCO captioning items.
    pixel_values: stacked tensor [B, 3, 384, 384]
    captions: list of strings
    """
    pixel_values = torch.stack([item["pixel_values"] for item in batch], dim=0)
    captions = [item["caption"] for item in batch]
    return {
        "pixel_values": pixel_values,
        "captions": captions,
    }


# ---------------------------------------------------------------------------
# DataLoader factory functions
# ---------------------------------------------------------------------------

def get_stage1_dataloader(
    split: str = "train",
    max_samples: int = None,
    batch_size: int = 4,
    num_workers: int = 2,
    shuffle: bool = None,
) -> DataLoader:
    """Return a DataLoader for Stage 1 (ROCO captioning)."""
    if shuffle is None:
        shuffle = (split == "train")
    dataset = ROCODataset(split=split, max_samples=max_samples)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_roco,
        num_workers=num_workers,
        pin_memory=True,
    )


def get_stage2_dataloader(
    split: str = "train",
    use_vqa_rad: bool = True,
    use_path_vqa: bool = True,
    use_slake: bool = True,
    max_samples_per_dataset: int = None,
    batch_size: int = 4,
    num_workers: int = 2,
    shuffle: bool = None,
) -> DataLoader:
    """Return a DataLoader for Stage 2 (VQA instruction tuning)."""
    if shuffle is None:
        shuffle = (split == "train")
    dataset = CombinedVQADataset(
        split=split,
        use_vqa_rad=use_vqa_rad,
        use_path_vqa=use_path_vqa,
        use_slake=use_slake,
        max_samples_per_dataset=max_samples_per_dataset,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_vqa,
        num_workers=num_workers,
        pin_memory=True,
    )


# ---------------------------------------------------------------------------
# Quick-test block
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Testing data_processing.py")
    print("=" * 60)

    # Test prompt formatting
    print("\n--- Prompt formatting ---")
    print(repr(format_caption_prompt()))
    print(repr(format_vqa_prompt("What is the abnormality?")))

    # Test preprocessor
    print("\n--- MedicalImagePreprocessor ---")
    preprocessor = MedicalImagePreprocessor(training=False)
    dummy_image = Image.fromarray(
        np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    )
    pixel_values = preprocessor(dummy_image)
    print(f"pixel_values shape: {pixel_values.shape}, dtype: {pixel_values.dtype}")

    # Test ROCO
    print("\n--- ROCO Dataset (train, 4 samples) ---")
    try:
        roco = ROCODataset(split="train", max_samples=4)
        print(f"Length: {len(roco)}")
        item = roco[0]
        print(f"Keys: {list(item.keys())}")
        print(f"pixel_values shape: {item['pixel_values'].shape}")
        print(f"caption[:80]: {item['caption'][:80]}")
    except Exception as e:
        print(f"ROCO failed: {e}")

    # Test VQA-RAD
    print("\n--- VQA-RAD Dataset (train, 4 samples) ---")
    try:
        vqa_rad = VQARADDataset(split="train", max_samples=4)
        print(f"Length: {len(vqa_rad)}")
        item = vqa_rad[0]
        print(f"Keys: {list(item.keys())}")
        print(f"question: {item['question']}")
        print(f"answer: {item['answer']}")
        print(f"answer_type: {item['answer_type']}")
    except Exception as e:
        print(f"VQA-RAD failed: {e}")

    # Test PathVQA
    print("\n--- PathVQA Dataset (train, 4 samples) ---")
    try:
        path_vqa = PathVQADataset(split="train", max_samples=4)
        print(f"Length: {len(path_vqa)}")
        item = path_vqa[0]
        print(f"question: {item['question']}")
        print(f"answer: {item['answer']}")
        print(f"answer_type: {item['answer_type']}")
    except Exception as e:
        print(f"PathVQA failed: {e}")

    # Test SLAKE
    print("\n--- SLAKE Dataset (train, 4 samples) ---")
    try:
        slake = SLAKEDataset(split="train", max_samples=4)
        print(f"Length: {len(slake)}")
        if len(slake) > 0:
            item = slake[0]
            print(f"question: {item['question']}")
            print(f"answer: {item['answer']}")
            print(f"answer_type: {item['answer_type']}")
    except Exception as e:
        print(f"SLAKE failed: {e}")

    # Test CombinedVQADataset
    print("\n--- CombinedVQADataset (train, 4 samples each) ---")
    try:
        combined = CombinedVQADataset(
            split="train",
            max_samples_per_dataset=4,
        )
        print(f"Total length: {len(combined)}")
        item = combined[0]
        print(f"Keys: {list(item.keys())}")
    except Exception as e:
        print(f"CombinedVQADataset failed: {e}")

    # Test collate functions
    print("\n--- Collate functions ---")
    try:
        batch = [
            {
                "pixel_values": torch.randn(3, 384, 384),
                "question": "What is shown?",
                "answer": "yes",
                "answer_type": "CLOSED",
                "dataset": "test",
            }
            for _ in range(2)
        ]
        collated = collate_vqa(batch)
        print(f"collate_vqa pixel_values shape: {collated['pixel_values'].shape}")

        batch_roco = [
            {"pixel_values": torch.randn(3, 384, 384), "caption": "A chest X-ray."}
            for _ in range(2)
        ]
        collated_roco = collate_roco(batch_roco)
        print(f"collate_roco pixel_values shape: {collated_roco['pixel_values'].shape}")
    except Exception as e:
        print(f"Collate test failed: {e}")

    print("\nDone.")

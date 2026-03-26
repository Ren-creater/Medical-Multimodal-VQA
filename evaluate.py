"""
evaluate.py
Evaluation script for Medical Multimodal VQA.

Computes:
  - Accuracy (exact match) for CLOSED questions
  - Token-level F1 for OPEN questions
  - BLEU-1 (corpus-level)
  - ROUGE-L
  - Clinical Entity Recall (keyword-based)

Reports per dataset and per question type (OPEN/CLOSED).
"""

import os
import json
import argparse
from typing import List, Dict, Tuple
from collections import defaultdict

import torch

from model import MedicalVQAModel

# ---------------------------------------------------------------------------
# Clinical entity keyword list (~50 terms)
# ---------------------------------------------------------------------------
CLINICAL_ENTITIES = [
    # Diseases / diagnoses
    "pneumonia", "tuberculosis", "carcinoma", "adenocarcinoma", "sarcoma",
    "lymphoma", "melanoma", "glioma", "fibrosis", "emphysema",
    "atelectasis", "effusion", "edema", "consolidation", "infiltrate",
    # Findings
    "fracture", "lesion", "nodule", "mass", "tumor", "tumour",
    "stenosis", "obstruction", "calcification", "hemorrhage", "haemorrhage",
    "infarction", "necrosis", "inflammation", "abscess", "cyst",
    "opacity", "hyperdensity", "hypodensity", "enhancement", "thickening",
    # Anatomy
    "lung", "liver", "kidney", "brain", "heart", "spine", "femur",
    "colon", "stomach", "pancreas", "thyroid", "prostate", "ovary",
    "breast", "aorta", "pleura", "peritoneum",
    # Descriptors
    "benign", "malignant", "bilateral", "unilateral", "focal", "diffuse",
    "acute", "chronic", "enlarged", "normal", "abnormal",
]

# Normalise to lowercase set for fast lookup
CLINICAL_ENTITIES_SET = set(e.lower() for e in CLINICAL_ENTITIES)


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------

def accuracy(predictions: List[str], references: List[str]) -> float:
    """Exact match accuracy after lowercasing and stripping."""
    if not predictions:
        return 0.0
    correct = sum(
        p.strip().lower() == r.strip().lower()
        for p, r in zip(predictions, references)
    )
    return correct / len(predictions)


def token_f1(pred: str, ref: str) -> float:
    """Compute token-level F1 between two strings."""
    pred_tokens = pred.strip().lower().split()
    ref_tokens = ref.strip().lower().split()
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)

    # Count common tokens
    pred_counter: Dict[str, int] = {}
    for t in pred_tokens:
        pred_counter[t] = pred_counter.get(t, 0) + 1
    ref_counter: Dict[str, int] = {}
    for t in ref_tokens:
        ref_counter[t] = ref_counter.get(t, 0) + 1

    common = sum(
        min(pred_counter.get(t, 0), cnt) for t, cnt in ref_counter.items()
    )
    if common == 0:
        return 0.0

    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def compute_token_f1(predictions: List[str], references: List[str]) -> float:
    """Average token F1 over a list of predictions."""
    if not predictions:
        return 0.0
    return sum(token_f1(p, r) for p, r in zip(predictions, references)) / len(predictions)


def bleu1(predictions: List[str], references: List[str]) -> float:
    """BLEU-1 (unigram precision) using nltk."""
    try:
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
    except ImportError:
        print("Warning: nltk not found. BLEU-1 set to 0.")
        return 0.0

    hypothesis_list = [p.strip().lower().split() for p in predictions]
    reference_list = [[r.strip().lower().split()] for r in references]

    # Filter out empty predictions
    filtered_hyp = []
    filtered_ref = []
    for h, r in zip(hypothesis_list, reference_list):
        if h:
            filtered_hyp.append(h)
            filtered_ref.append(r)
        else:
            filtered_hyp.append([""])
            filtered_ref.append(r)

    smoother = SmoothingFunction().method1
    score = corpus_bleu(
        filtered_ref,
        filtered_hyp,
        weights=(1.0, 0.0, 0.0, 0.0),
        smoothing_function=smoother,
    )
    return float(score)


def rouge_l(predictions: List[str], references: List[str]) -> float:
    """ROUGE-L using rouge_score library."""
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        print("Warning: rouge_score not found. ROUGE-L set to 0.")
        return 0.0

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    scores = []
    for pred, ref in zip(predictions, references):
        result = scorer.score(ref.strip(), pred.strip())
        scores.append(result["rougeL"].fmeasure)
    return sum(scores) / max(len(scores), 1)


def clinical_entity_recall(predictions: List[str], references: List[str]) -> float:
    """
    Keyword-based clinical entity recall.
    For each sample: find entities present in reference, check if present in prediction.
    Average recall across all samples that have at least one entity in the reference.
    """
    recall_scores = []
    for pred, ref in zip(predictions, references):
        pred_lower = pred.strip().lower()
        ref_lower = ref.strip().lower()

        # Entities present in the reference
        ref_entities = [e for e in CLINICAL_ENTITIES_SET if e in ref_lower]
        if not ref_entities:
            continue  # skip samples with no entities in reference

        # Entities from reference also present in prediction
        recalled = sum(1 for e in ref_entities if e in pred_lower)
        recall_scores.append(recalled / len(ref_entities))

    return sum(recall_scores) / max(len(recall_scores), 1) if recall_scores else 0.0


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate_dataset(
    model,
    dataset_cls,
    split: str,
    max_samples: int,
    device: torch.device,
    dataset_name: str,
) -> Dict:
    """
    Run generation on a dataset and compute all metrics.
    Returns a dict of results.
    """
    from data_processing import format_vqa_prompt

    try:
        dataset = dataset_cls(split=split, max_samples=max_samples)
    except Exception as e:
        print(f"Could not load dataset {dataset_name}: {e}")
        return {}

    if len(dataset) == 0:
        print(f"  Dataset {dataset_name} is empty.")
        return {}

    print(f"\nEvaluating on {dataset_name} ({len(dataset)} samples)...")

    all_predictions = []
    all_references = []
    all_answer_types = []

    model.vision_model.eval()
    model.multi_scale_pool.eval()
    model.visual_projection.eval()
    model.llm.eval()

    for i in range(len(dataset)):
        item = dataset[i]
        pixel_values = item["pixel_values"].unsqueeze(0).to(device)
        question = item["question"]
        answer = item["answer"]
        answer_type = item.get("answer_type", "OPEN")

        prompt = format_vqa_prompt(question)
        try:
            with torch.no_grad():
                prediction = model.generate(
                    pixel_values=pixel_values,
                    prompt=prompt,
                    max_new_tokens=64,
                    temperature=0.0,  # greedy
                )
        except Exception as e:
            if i < 2:
                import traceback; traceback.print_exc()
            print(f"  Warning: generation failed for sample {i}: {e}")
            prediction = ""

        all_predictions.append(prediction)
        all_references.append(answer)
        all_answer_types.append(answer_type)

        if (i + 1) % 50 == 0:
            print(f"  Progress: {i+1}/{len(dataset)}")

    # Split by answer type
    closed_preds = [p for p, t in zip(all_predictions, all_answer_types) if t == "CLOSED"]
    closed_refs = [r for r, t in zip(all_references, all_answer_types) if t == "CLOSED"]
    open_preds = [p for p, t in zip(all_predictions, all_answer_types) if t == "OPEN"]
    open_refs = [r for r, t in zip(all_references, all_answer_types) if t == "OPEN"]

    results = {
        "dataset": dataset_name,
        "total_samples": len(all_predictions),
        "overall": {
            "accuracy": accuracy(all_predictions, all_references),
            "token_f1": compute_token_f1(all_predictions, all_references),
            "bleu1": bleu1(all_predictions, all_references),
            "rouge_l": rouge_l(all_predictions, all_references),
            "clinical_entity_recall": clinical_entity_recall(all_predictions, all_references),
        },
        "closed": {
            "n_samples": len(closed_preds),
            "accuracy": accuracy(closed_preds, closed_refs) if closed_preds else None,
            "token_f1": compute_token_f1(closed_preds, closed_refs) if closed_preds else None,
        },
        "open": {
            "n_samples": len(open_preds),
            "token_f1": compute_token_f1(open_preds, open_refs) if open_preds else None,
            "bleu1": bleu1(open_preds, open_refs) if open_preds else None,
            "rouge_l": rouge_l(open_preds, open_refs) if open_preds else None,
            "clinical_entity_recall": (
                clinical_entity_recall(open_preds, open_refs) if open_preds else None
            ),
        },
        "examples": [
            {
                "question": dataset[i]["question"],
                "reference": all_references[i],
                "prediction": all_predictions[i],
                "answer_type": all_answer_types[i],
            }
            for i in range(min(10, len(all_predictions)))
        ],
    }
    return results


def print_results_table(results_list: List[Dict]):
    """Print a formatted results table."""
    print("\n" + "=" * 80)
    print(f"{'Dataset':<20} {'Type':<8} {'N':<6} {'Acc':<8} {'F1':<8} {'BLEU-1':<8} {'ROUGE-L':<8} {'CER':<8}")
    print("-" * 80)

    for res in results_list:
        if not res:
            continue
        name = res["dataset"]

        # Overall
        ov = res["overall"]
        print(
            f"{name:<20} {'OVERALL':<8} {res['total_samples']:<6} "
            f"{ov['accuracy']:.4f}   {ov['token_f1']:.4f}   "
            f"{ov['bleu1']:.4f}   {ov['rouge_l']:.4f}   "
            f"{ov['clinical_entity_recall']:.4f}"
        )

        # CLOSED
        cl = res["closed"]
        if cl["n_samples"] > 0:
            acc = cl["accuracy"] if cl["accuracy"] is not None else 0.0
            f1 = cl["token_f1"] if cl["token_f1"] is not None else 0.0
            print(
                f"{'':<20} {'CLOSED':<8} {cl['n_samples']:<6} "
                f"{acc:.4f}   {f1:.4f}   {'N/A':<8} {'N/A':<8} {'N/A':<8}"
            )

        # OPEN
        op = res["open"]
        if op["n_samples"] > 0:
            f1 = op["token_f1"] if op["token_f1"] is not None else 0.0
            b1 = op["bleu1"] if op["bleu1"] is not None else 0.0
            rl = op["rouge_l"] if op["rouge_l"] is not None else 0.0
            cer = op["clinical_entity_recall"] if op["clinical_entity_recall"] is not None else 0.0
            print(
                f"{'':<20} {'OPEN':<8} {op['n_samples']:<6} "
                f"{'N/A':<8} {f1:.4f}   {b1:.4f}   {rl:.4f}   {cer:.4f}"
            )

    print("=" * 80)
    print("Acc=Accuracy, F1=Token F1, BLEU-1=BLEU-1, ROUGE-L=ROUGE-L, CER=Clinical Entity Recall")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Medical VQA model")
    parser.add_argument(
        "--checkpoint_dir", type=str, required=True,
        help="Path to model checkpoint directory"
    )
    parser.add_argument("--stage", type=int, default=2, choices=[1, 2])
    parser.add_argument("--output_file", type=str, default="results.json")
    parser.add_argument("--max_samples_per_dataset", type=int, default=None,
                        help="Max test samples per dataset (None = all)")
    return parser.parse_args()


def main():
    args = parse_args()

    # Install optional dependencies at runtime
    try:
        import nltk
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)
    except Exception:
        pass

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ---------------------------------------------------------------------- #
    # Load model
    # ---------------------------------------------------------------------- #
    print(f"\nLoading model from checkpoint: {args.checkpoint_dir}")
    model = MedicalVQAModel(
        stage=args.stage,
        load_in_4bit=True,
    )
    model.load_checkpoint(args.checkpoint_dir)

    # Move non-LLM components to device
    model.vision_model = model.vision_model.to(device)
    model.multi_scale_pool = model.multi_scale_pool.to(device)
    model.visual_projection = model.visual_projection.to(device)

    # ---------------------------------------------------------------------- #
    # Evaluate on each dataset
    # ---------------------------------------------------------------------- #
    from data_processing import VQARADDataset, PathVQADataset, SLAKEDataset

    dataset_configs = [
        (VQARADDataset, "test", "vqa-rad"),
        (PathVQADataset, "test", "path-vqa"),
        (SLAKEDataset, "test", "slake"),
    ]

    all_results = []
    for dataset_cls, split, name in dataset_configs:
        res = evaluate_dataset(
            model=model,
            dataset_cls=dataset_cls,
            split=split,
            max_samples=args.max_samples_per_dataset,
            device=device,
            dataset_name=name,
        )
        if res:
            all_results.append(res)

    # ---------------------------------------------------------------------- #
    # Print and save results
    # ---------------------------------------------------------------------- #
    print_results_table(all_results)

    # Save to JSON
    output = {
        "checkpoint_dir": args.checkpoint_dir,
        "stage": args.stage,
        "datasets": all_results,
    }
    with open(args.output_file, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to: {args.output_file}")

    # Summary stats
    print("\n--- Summary ---")
    for res in all_results:
        if res:
            ov = res["overall"]
            print(
                f"{res['dataset']:20s}: "
                f"Acc={ov['accuracy']:.4f}, "
                f"F1={ov['token_f1']:.4f}, "
                f"ROUGE-L={ov['rouge_l']:.4f}"
            )


if __name__ == "__main__":
    main()

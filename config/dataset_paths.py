"""
Dataset paths for training. Updated for new layout: datasets/balanced/<head_dataset>/train*.jsonl.
Use these in run_auto_train.py and approach3 train scripts.
"""

from pathlib import Path
from typing import List, Tuple

# Base dir for balanced (per-head) data
ROOT = Path(__file__).resolve().parent.parent
DATASETS_BALANCED = ROOT / "datasets" / "balanced"

# Secrets dataset path — if you renamed the secrets folder, change this (e.g. "secrets_dataset/train.jsonl").
SECRETS_TRAIN_PATH = "secrets_dataset_8lakh/train.jsonl"

# Phase 2 heads and their train file paths under datasets/balanced/
# (head_id, relative path from DATASETS_BALANCED)
PHASE2_HEADS_AND_PATHS: List[Tuple[str, str]] = [
    ("pii", "pii_dataset_57_entities/Train_pii.jsonl"),
    ("pci", "pci_dataset_labels_35_37_entities/train.jsonl"),
    ("phi", "phi_dataset_40_entities/train.jsonl"),
    ("finance", "financial_dataset_entities/train.jsonl"),
    ("secrets", SECRETS_TRAIN_PATH),
]


def get_phase2_train_path(head_id: str) -> Path:
    """Return full path to train file for the given head. Raises KeyError if head unknown."""
    for hid, rel in PHASE2_HEADS_AND_PATHS:
        if hid == head_id:
            return DATASETS_BALANCED / rel
    raise KeyError(f"Unknown head: {head_id}. Known: {[h for h, _ in PHASE2_HEADS_AND_PATHS]}")


def get_all_phase2_train_paths() -> List[Tuple[str, Path]]:
    """Return [(head_id, full_path), ...] for all Phase 2 heads."""
    return [(hid, DATASETS_BALANCED / rel) for hid, rel in PHASE2_HEADS_AND_PATHS]


# Keep/drop XGBoost training: generated CSV per head (from scripts/generate_keep_drop_dataset.py)
KEEP_DROP_DATASET_DIR = DATASETS_BALANCED / "keep_drop_training"

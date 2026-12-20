"""
Download MuRIL Large (google/muril-large-cased) for offline training and inference.
Best accuracy for Indian languages (17 Indic, 1024-d). Saves to downloaded_models/muril-large-cased.

Run from project root: python scripts/download_default_model.py
Requires: pip install transformers torch
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOWNLOADED = ROOT / "downloaded_models"
ENCODER_HF_ID = "google/muril-large-cased"
ENCODER_DIR = DOWNLOADED / "muril-large-cased"


def main():
    DOWNLOADED.mkdir(parents=True, exist_ok=True)

    if ENCODER_DIR.is_dir() and (ENCODER_DIR / "config.json").exists():
        print(f"[download] Already present: {ENCODER_DIR}")
        return

    print(f"[download] Downloading {ENCODER_HF_ID} -> {ENCODER_DIR} ...")
    from transformers import AutoTokenizer, AutoModel

    tokenizer = AutoTokenizer.from_pretrained(ENCODER_HF_ID)
    model = AutoModel.from_pretrained(ENCODER_HF_ID)
    ENCODER_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(ENCODER_DIR)
    model.save_pretrained(ENCODER_DIR)
    print(f"[download] Saved to {ENCODER_DIR}")


if __name__ == "__main__":
    main()
    sys.exit(0)

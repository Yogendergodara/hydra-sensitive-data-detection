"""
Remove saved models so you can train from scratch (clean slate).

Removes:
  - saved_models/latest
  - saved_models/previous
  - saved_models/hydra_naamapadam (Phase 1 output)
  - saved_models/hydra_after_* (Phase 2 step outputs)

Does NOT remove saved_models/backup/ (you can delete that folder manually if needed).

Run from project root: python scripts/clean_for_fresh_training.py
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAVED_MODELS = ROOT / "saved_models"


def main():
    if not SAVED_MODELS.is_dir():
        print(f"[clean] No {SAVED_MODELS} — nothing to remove.")
        return

    removed = []
    # Slots used by API (latest, previous)
    for name in ("latest", "previous"):
        path = SAVED_MODELS / name
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
            removed.append(name)
    # Auto-train Phase 1 output
    phase1 = SAVED_MODELS / "hydra_naamapadam"
    if phase1.is_dir():
        shutil.rmtree(phase1, ignore_errors=True)
        removed.append("hydra_naamapadam")
    # Auto-train Phase 2 step outputs
    for p in SAVED_MODELS.iterdir():
        if p.is_dir() and p.name.startswith("hydra_after_"):
            shutil.rmtree(p, ignore_errors=True)
            removed.append(p.name)

    if removed:
        print(f"[clean] Removed: {', '.join(removed)}. You can now train from scratch.")
    else:
        print("[clean] No saved model dirs to remove.")


if __name__ == "__main__":
    main()
    sys.exit(0)

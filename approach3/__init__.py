"""
Approach 3: gate, parallel XGBoost (per head), keep/drop (per head). Models saved under saved_models/xgboost.
Train with scripts in this package; use inference.xgboost_pipeline for detection with Hydra + XGBoost.
"""

from pathlib import Path

# Phase 2 heads (same as run_auto_train Phase 2)
XGBOOST_HEADS = ("pii", "pci", "phi", "finance", "secrets")
XGBOOST_MODEL_DIR = Path(__file__).resolve().parent.parent / "saved_models" / "xgboost"

__all__ = ["XGBOOST_HEADS", "XGBOOST_MODEL_DIR"]

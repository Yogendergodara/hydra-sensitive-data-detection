"""
Load saved XGBoost models (gate, parallel, keep_drop) from saved_models/xgboost.
"""

import pickle
from pathlib import Path
from typing import Any, Dict, Optional

from approach3 import XGBOOST_HEADS, XGBOOST_MODEL_DIR


def load_xgboost_models(xgboost_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Load gate, all parallel, and all keep_drop models from xgboost_dir.
    Returns dict with keys: gate, parallel, keep_drop.
    - gate: {"model": xgb, "feature_columns": list} or None
    - parallel: {"pii": {...}, "pci": {...}, ...} each {"model", "feature_columns", "label2idx", "idx2label"}
    - keep_drop: {"pii": {"model", "feature_columns"}, ...}
    """
    d = Path(xgboost_dir) if xgboost_dir else XGBOOST_MODEL_DIR
    out = {"gate": None, "parallel": {}, "keep_drop": {}}

    gate_path = d / "gate.pkl"
    if gate_path.exists():
        with open(gate_path, "rb") as f:
            out["gate"] = pickle.load(f)

    for head in XGBOOST_HEADS:
        p_par = d / f"{head}_parallel.pkl"
        if p_par.exists():
            with open(p_par, "rb") as f:
                out["parallel"][head] = pickle.load(f)
        p_kd = d / f"{head}_keep_drop.pkl"
        if p_kd.exists():
            with open(p_kd, "rb") as f:
                out["keep_drop"][head] = pickle.load(f)

    return out

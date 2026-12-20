"""
XGBoost inference: load gate, parallel, keep_drop models and run Approach 3 pipeline with Hydra.
"""

from approach3.inference.loader import load_xgboost_models
from approach3.inference.xgboost_pipeline import run_approach3, run_xgboost_only, gate_predict

__all__ = ["load_xgboost_models", "run_approach3", "run_xgboost_only", "gate_predict"]

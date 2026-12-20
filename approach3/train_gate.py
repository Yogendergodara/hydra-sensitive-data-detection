"""
Train the gate XGBoost model (document-level: sensitive or not).
Run from project root: python -m approach3.train_gate [path1.jsonl path2.jsonl ...]
If no paths given, uses datasets/balanced/*.jsonl.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split

from data.loaders import load_json
from approach3.features import doc_features, doc_feature_columns
from approach3 import XGBOOST_MODEL_DIR
from config.dataset_paths import DATASETS_BALANCED, get_all_phase2_train_paths

# Default: all Phase 2 train files from new layout (datasets/balanced/<head_dataset>/train*.jsonl)
def _default_gate_paths() -> list:
    return [p for _, p in get_all_phase2_train_paths() if p.exists()]


def main():
    ap = argparse.ArgumentParser(description="Train gate XGBoost (doc-level sensitive/not)")
    ap.add_argument("paths", nargs="*", help="JSONL paths (default: datasets/balanced/*.jsonl)")
    ap.add_argument("--max-samples", type=int, default=None, help="Cap total docs (e.g. 200000)")
    ap.add_argument("--test-size", type=float, default=0.15, help="Fraction for validation")
    ap.add_argument("--out-dir", type=str, default=None, help="Output dir (default: saved_models/xgboost)")
    args = ap.parse_args()

    paths = args.paths
    if not paths:
        paths = _default_gate_paths()
        if not paths:
            print("No JSONL paths given and no Phase 2 train files in datasets/balanced/ found. Exiting.")
            sys.exit(1)

    rows = []
    for p in paths:
        samples = load_json(p, max_samples=args.max_samples)
        for s in samples:
            feats = doc_features(s.text)
            label = 1 if s.spans else 0
            feats["label"] = label
            rows.append(feats)
    if not rows:
        print("No samples loaded. Exiting.")
        sys.exit(1)

    df = pd.DataFrame(rows)
    cols = doc_feature_columns()
    X = df[cols]
    y = df["label"]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=args.test_size, random_state=42, stratify=y)

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=10,
    )

    out_dir = Path(args.out_dir) if args.out_dir else XGBOOST_MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gate.pkl"
    import pickle
    with open(out_path, "wb") as f:
        pickle.dump({"model": model, "feature_columns": cols}, f)
    print(f"Saved gate model to {out_path}")


if __name__ == "__main__":
    main()

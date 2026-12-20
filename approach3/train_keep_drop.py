"""
Train per-head keep/drop XGBoost (prediction-level: keep=1 if Hydra prediction matches gold, else 0).

Pipeline (create CSV at generation time; at training time only load CSV and train):
  1. Create CSV dataset now (generation time): run scripts/generate_keep_drop_dataset.py → writes
     datasets/balanced/keep_drop_training/{head}_keep_drop.csv. Do not build dataset at training time.
  2. Training (only load CSV): python -m approach3.train_keep_drop --data-dir datasets/balanced/keep_drop_training

Optional on-the-fly mode (no pre-generated CSV): --hydra-dir saved_models/latest [paths...]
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

from config.categories import CATEGORY_ENTITIES
from data.loaders import load_json
from inference.detector import HydraDetector
from approach3.features import span_features, span_feature_columns
from approach3.span_utils import spans_overlap
from approach3 import XGBOOST_HEADS, XGBOOST_MODEL_DIR
from config.dataset_paths import get_phase2_train_path


def _default_path_for_head(head: str) -> Path:
    return get_phase2_train_path(head)


# Tuned for high accuracy (target ~99% when data is good)
XGB_KEEP_DROP_PARAMS = dict(
    n_estimators=350,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    min_child_weight=3,
    reg_alpha=0.1,
    reg_lambda=1.0,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42,
)


def main():
    ap = argparse.ArgumentParser(description="Train keep/drop XGBoost per head")
    ap.add_argument("--hydra-dir", type=str, default=None, help="Hydra checkpoint (required if not using --data/--data-dir)")
    ap.add_argument("--data-dir", type=str, default=None, help="Dir with {head}_keep_drop.csv (from generate_keep_drop_dataset.py)")
    ap.add_argument("--data", type=str, default=None, help="Single CSV for one head (use with --head)")
    ap.add_argument("--head", choices=list(XGBOOST_HEADS), default=None, help="Train only this head")
    ap.add_argument("paths", nargs="*", help="JSONL paths (only when not using --data/--data-dir)")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=0.25, help="Hydra threshold when generating on the fly")
    ap.add_argument("--test-size", type=float, default=0.15)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--early-stopping", type=int, default=40, help="Early stopping rounds (0=off)")
    args = ap.parse_args()

    use_csv = args.data_dir or args.data
    if use_csv and args.hydra_dir:
        print("Use either --data-dir/--data OR --hydra-dir, not both.")
        sys.exit(1)
    if args.data and not args.head:
        print("When using --data, specify --head.")
        sys.exit(1)
    if not use_csv:
        args.hydra_dir = args.hydra_dir or "saved_models/latest"
        hydra_dir = ROOT / args.hydra_dir
        if not (hydra_dir / "hydra.pt").exists():
            print(f"Hydra checkpoint not found at {hydra_dir}. Train Hydra first or use --data-dir with generated CSV.")
            sys.exit(1)

    heads = [args.head] if args.head else list(XGBOOST_HEADS)
    out_dir = Path(args.out_dir) if args.out_dir else XGBOOST_MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = span_feature_columns()

    if use_csv:
        detector = None
    else:
        detector = HydraDetector(str(ROOT / args.hydra_dir))

    for head in heads:
        if use_csv:
            if args.data:
                csv_path = Path(args.data)
            else:
                csv_path = (ROOT / args.data_dir) / f"{head}_keep_drop.csv"
            if not csv_path.exists():
                print(f"Skipping {head}: CSV not found {csv_path}")
                continue
            df = pd.read_csv(csv_path)
            required = cols + ["keep_drop"]
            missing = [c for c in required if c not in df.columns]
            if missing:
                print(f"Skipping {head}: missing columns {missing} in {csv_path}")
                continue
            df = df[required].dropna()
        else:
            paths = args.paths
            if not paths:
                try:
                    p = _default_path_for_head(head)
                except KeyError:
                    print(f"Skipping {head}: unknown head.")
                    continue
                if not p.exists():
                    print(f"Skipping {head}: not found {p}")
                    continue
                paths = [p]
            rows = []
            head_entities = set(CATEGORY_ENTITIES.get(head, []))
            for p in paths:
                samples = load_json(p, max_samples=args.max_samples)
                for s in samples:
                    gold = [(sp.start, sp.end) for sp in s.spans if sp.label in head_entities]
                    preds = detector.detect(s.text, active_heads={head}, threshold=args.threshold)
                    for pred in preds:
                        if pred["category"] != head:
                            continue
                        keep = 0
                        for gs, ge in gold:
                            if spans_overlap(pred["start"], pred["end"], gs, ge):
                                keep = 1
                                break
                        feats = span_features(
                            pred["span"], category=pred["category"], hydra_score=pred["score"],
                        )
                        feats["keep_drop"] = keep
                        rows.append(feats)
            if not rows:
                print(f"No rows for head {head}. Skip.")
                continue
            df = pd.DataFrame(rows)

        X = df[cols]
        y = df["keep_drop"].astype(int)
        n_keep = int((y == 1).sum())
        n_drop = len(y) - n_keep
        scale_pos_weight = (n_drop / max(n_keep, 1)) if n_keep > 0 and n_drop > 0 else 1.0

        try:
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=args.test_size, random_state=42, stratify=y
            )
        except ValueError:
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=args.test_size, random_state=42)

        model = xgb.XGBClassifier(
            **XGB_KEEP_DROP_PARAMS,
            scale_pos_weight=scale_pos_weight,
        )
        evals = [(X_val, y_val)]
        fit_kw = dict(
            eval_set=evals,
            verbose=20,
        )
        if args.early_stopping > 0:
            fit_kw["early_stopping_rounds"] = args.early_stopping

        model.fit(X_train, y_train, **fit_kw)

        import pickle
        out_path = out_dir / f"{head}_keep_drop.pkl"
        with open(out_path, "wb") as f:
            pickle.dump({"model": model, "feature_columns": cols}, f)
        print(f"Saved {head} keep_drop model to {out_path} (train keep={n_keep} drop={n_drop})")


if __name__ == "__main__":
    main()

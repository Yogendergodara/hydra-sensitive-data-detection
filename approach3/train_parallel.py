"""
Train per-head parallel XGBoost classifiers (span-level: entity or O).
Run from project root: python -m approach3.train_parallel [--head pii] [paths...]
If no paths given, uses datasets/balanced/<head>.jsonl (finance -> financial.jsonl).

To train only one head (e.g. PII): use --head pii. Then in detection you can use
"Only XGBoost" with just the PII head selected for best accuracy on that category.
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
from approach3.features import span_features, span_feature_columns
from approach3.span_utils import enumerate_spans, spans_overlap
from approach3 import XGBOOST_HEADS, XGBOOST_MODEL_DIR
from config.dataset_paths import get_phase2_train_path

# Head -> default train path (new layout: datasets/balanced/<head_dataset>/train*.jsonl)
def _default_path_for_head(head: str) -> Path:
    return get_phase2_train_path(head)


def main():
    ap = argparse.ArgumentParser(description="Train parallel XGBoost per head (span-level)")
    ap.add_argument("--head", choices=list(XGBOOST_HEADS), default=None, help="Train only this head (default: all)")
    ap.add_argument("paths", nargs="*", help="JSONL paths for this head (default: datasets/balanced/<head>.jsonl)")
    ap.add_argument("--max-samples", type=int, default=None, help="Max samples per file")
    ap.add_argument("--neg-ratio", type=float, default=2.0, help="Max O spans per doc as ratio of positive count (cap)")
    ap.add_argument("--test-size", type=float, default=0.15)
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args()

    heads = [args.head] if args.head else list(XGBOOST_HEADS)
    out_dir = Path(args.out_dir) if args.out_dir else XGBOOST_MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = span_feature_columns()

    for head in heads:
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
        for p in paths:
            samples = load_json(p, max_samples=args.max_samples)
            head_entities = set(CATEGORY_ENTITIES.get(head, []))
            for s in samples:
                gold = [(sp.start, sp.end, sp.label) for sp in s.spans if sp.label in head_entities]
                for start, end, label in gold:
                    span_text = s.text[start:end]
                    feats = span_features(span_text, category=head, hydra_score=0.0)
                    feats["label"] = label
                    rows.append(feats)
                # Negative sampling: spans that don't overlap any gold
                all_spans = enumerate_spans(s.text, max_span_width=10)
                n_pos = len(gold)
                neg_cap = max(10, int(n_pos * args.neg_ratio))
                neg_count = 0
                for start, end, span_text in all_spans:
                    if neg_count >= neg_cap:
                        break
                    if any(spans_overlap(start, end, gs, ge) for gs, ge, _ in gold):
                        continue
                    feats = span_features(span_text, category=head, hydra_score=0.0)
                    feats["label"] = "O"
                    rows.append(feats)
                    neg_count += 1

        if not rows:
            print(f"No rows for head {head}. Skip.")
            continue

        df = pd.DataFrame(rows)
        X = df[cols]
        y = df["label"]
        labels = sorted(y.unique())
        label2idx = {l: i for i, l in enumerate(labels)}
        y_num = y.map(label2idx)
        X_train, X_val, y_train, y_val = train_test_split(
            X, y_num, test_size=args.test_size, random_state=42, stratify=y_num
        )

        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=42,
            num_class=len(labels),
            objective="multi:softprob",
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=10,
        )

        import pickle
        out_path = out_dir / f"{head}_parallel.pkl"
        with open(out_path, "wb") as f:
            pickle.dump({"model": model, "feature_columns": cols, "label2idx": label2idx, "idx2label": labels}, f)
        print(f"Saved {head} parallel model to {out_path}")


if __name__ == "__main__":
    main()

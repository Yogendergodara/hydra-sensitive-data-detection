"""
Generate keep/drop training dataset for the 5 keep/drop XGBoost models (one per head).

We have 5 keep/drop models: pii, pci, phi, finance, secrets. This script produces 5 CSV files,
one per head, used to train those models.

Two modes:
  --from-gold-only  No Hydra needed. Build CSV from gold spans (keep=1) + non-overlapping spans (drop=0). Use when Hydra is not trained yet.
  (default)         Run Hydra on labeled data, compare predictions to gold (keep=1 if match else 0). Needs saved_models/latest.

Run from project root:
  python scripts/generate_keep_drop_dataset.py --from-gold-only [--out-dir datasets/balanced/keep_drop_training] [--balance]
  python scripts/generate_keep_drop_dataset.py --hydra-dir saved_models/latest [--balance]  # when Hydra exists
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.categories import CATEGORY_ENTITIES
from config.dataset_paths import get_phase2_train_path
from data.loaders import load_json
from approach3.features import span_features, span_feature_columns
from approach3.span_utils import spans_overlap, enumerate_spans
from approach3 import XGBOOST_HEADS

cols = span_feature_columns() + ["keep_drop"]


def _generate_from_gold_only(out_dir: Path, head: str, max_samples: int | None, balance: bool) -> None:
    """Build keep_drop CSV from gold spans (keep=1) and non-overlapping enumerated spans (drop=0). No Hydra."""
    import pandas as pd
    train_path = get_phase2_train_path(head)
    if not train_path.exists():
        print(f"Skipping {head}: not found {train_path}")
        return
    samples = load_json(train_path, max_samples=max_samples)
    head_entities = set(CATEGORY_ENTITIES.get(head, []))
    rows = []
    for s in samples:
        gold = [(sp.start, sp.end, s.text[sp.start:sp.end]) for sp in s.spans if sp.label in head_entities]
        for gs, ge, span_text in gold:
            feats = span_features(span_text, category=head, hydra_score=1.0)
            feats["keep_drop"] = 1
            rows.append(feats)
        # Add drop examples: spans that don't overlap any gold (cap per doc)
        drop_count = 0
        for start, end, span_text in enumerate_spans(s.text, max_span_width=8):
            if any(spans_overlap(start, end, gs, ge) for gs, ge, _ in gold):
                continue
            if drop_count >= max(50, 2 * len(gold)):
                break
            feats = span_features(span_text, category=head, hydra_score=0.0)
            feats["keep_drop"] = 0
            rows.append(feats)
            drop_count += 1
    if not rows:
        print(f"No rows for {head}. Skip.")
        return
    df = pd.DataFrame(rows)
    n_keep = int((df["keep_drop"] == 1).sum())
    n_drop = len(df) - n_keep
    print(f"[{head}] from-gold: keep={n_keep}, drop={n_drop}")
    if balance and n_keep > 0 and n_drop > 0:
        target_minority = max(n_keep, n_drop) // 3
        df_keep = df[df["keep_drop"] == 1]
        df_drop = df[df["keep_drop"] == 0]
        if n_keep < target_minority:
            extra = df_keep.sample(n=min(target_minority - n_keep, len(df_keep)), replace=True, random_state=42)
            df = pd.concat([df, extra], ignore_index=True)
        if n_drop < target_minority:
            extra = df_drop.sample(n=min(target_minority - n_drop, len(df_drop)), replace=True, random_state=43)
            df = pd.concat([df, extra], ignore_index=True)
        df = df.sample(frac=1, random_state=44).reset_index(drop=True)
    out_path = out_dir / f"{head}_keep_drop.csv"
    df[cols].to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(df)} rows)")


def main():
    ap = argparse.ArgumentParser(description="Generate keep/drop training CSV per head")
    ap.add_argument("--hydra-dir", type=str, default="saved_models/latest", help="Hydra checkpoint dir")
    ap.add_argument("--out-dir", type=str, default=None, help="Output dir (default: datasets/balanced/keep_drop_training)")
    ap.add_argument("--head", choices=list(XGBOOST_HEADS), default=None, help="Generate for one head only")
    ap.add_argument("--max-samples", type=int, default=None, help="Max labeled samples per head")
    ap.add_argument("--threshold", type=float, default=0.25, help="Hydra score threshold (lower = more predictions)")
    ap.add_argument("--balance", action="store_true", help="Oversample minority class so keep_drop ratio is at least 1:3 (max 3:1)")
    ap.add_argument("--from-gold-only", action="store_true", help="No Hydra. Build CSV from gold spans (keep=1) + other spans (drop=0). Use when Hydra not trained.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "datasets" / "balanced" / "keep_drop_training"
    out_dir.mkdir(parents=True, exist_ok=True)
    heads = [args.head] if args.head else list(XGBOOST_HEADS)

    if args.from_gold_only:
        print("Generating keep_drop dataset from gold only (no Hydra).")
        for head in heads:
            try:
                _generate_from_gold_only(out_dir, head, args.max_samples, args.balance)
            except KeyError:
                print(f"Skipping {head}: unknown head.")
        print("Done. Use approach3.train_keep_drop --data-dir", str(out_dir), "to train.")
        return

    hydra_dir = ROOT / args.hydra_dir
    if not (hydra_dir / "hydra.pt").exists():
        print(f"Hydra checkpoint not found: {hydra_dir}. Train Hydra first, or run with --from-gold-only to generate from gold labels only.")
        sys.exit(1)
    from inference.detector import HydraDetector
    print(f"Loading Hydra from {hydra_dir}...")
    detector = HydraDetector(str(hydra_dir))

    import pandas as pd
    for head in heads:
        try:
            train_path = get_phase2_train_path(head)
        except KeyError:
            print(f"Skipping {head}: unknown head.")
            continue
        if not train_path.exists():
            print(f"Skipping {head}: not found {train_path}")
            continue

        samples = load_json(train_path, max_samples=args.max_samples)
        head_entities = set(CATEGORY_ENTITIES.get(head, []))
        rows = []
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
                    pred["span"],
                    category=pred["category"],
                    hydra_score=pred["score"],
                )
                feats["keep_drop"] = keep
                rows.append(feats)

        if not rows:
            print(f"No rows for {head}. Skip.")
            continue

        df = pd.DataFrame(rows)
        n_keep = int((df["keep_drop"] == 1).sum())
        n_drop = len(df) - n_keep
        print(f"[{head}] raw: keep={n_keep}, drop={n_drop}")

        if args.balance and n_keep > 0 and n_drop > 0:
            target_minority = max(n_keep, n_drop) // 3
            df_keep = df[df["keep_drop"] == 1]
            df_drop = df[df["keep_drop"] == 0]
            if n_keep < target_minority:
                extra = df_keep.sample(n=target_minority - n_keep, replace=True, random_state=42)
                df = pd.concat([df, extra], ignore_index=True)
            if n_drop < target_minority:
                extra = df_drop.sample(n=target_minority - n_drop, replace=True, random_state=43)
                df = pd.concat([df, extra], ignore_index=True)
            df = df.sample(frac=1, random_state=44).reset_index(drop=True)
            n_keep = int((df["keep_drop"] == 1).sum())
            n_drop = len(df) - n_keep
            print(f"[{head}] after balance: keep={n_keep}, drop={n_drop}")

        out_path = out_dir / f"{head}_keep_drop.csv"
        df[cols].to_csv(out_path, index=False)
        print(f"Wrote {out_path} ({len(df)} rows)")

    print("Done. Use approach3.train_keep_drop --data-dir", str(out_dir), "to train from these files.")


if __name__ == "__main__":
    main()

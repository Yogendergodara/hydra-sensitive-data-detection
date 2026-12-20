"""
Approach 3: Run Hydra and XGBoost parallel classifiers in parallel, merge results, run keep_drop.
Returns same format as HydraDetector.detect(): list of {category, label, start, end, span, score}.

Merge layer: _merge_results() combines Hydra + XGBoost findings (union by category, dedupe overlapping
spans same-category only). Then _dedupe_cross_category() collapses overlapping spans from different
heads (e.g. PCI and Finance both flag same "credit card") to one result (higher score wins).
Then _apply_keep_drop() filters the merged list.
"""

import numpy as np
from typing import Any, Dict, List, Optional, Set

from approach3.features import span_features, span_feature_columns
from approach3.span_utils import enumerate_spans


def run_approach3(
    text: str,
    hydra_results: List[Dict],
    xgboost_models: Dict[str, Any],
    active_heads: Optional[Set[str]] = None,
    threshold_parallel: float = 0.5,
    max_span_width: int = 10,
    cross_category_dedup: bool = True,
) -> List[Dict]:
    """
    Merge Hydra results with XGBoost parallel predictions, then run keep_drop on each finding.
    - hydra_results: from HydraDetector.detect(text, active_heads=..., threshold=...)
    - xgboost_models: from load_xgboost_models()
    - active_heads: heads to consider (default: all that have parallel/keep_drop models)
    Returns list of {category, label, start, end, span, score}.
    """
    if active_heads is None:
        active_heads = set(xgboost_models.get("parallel", {}).keys()) | set(xgboost_models.get("keep_drop", {}).keys())
    if not active_heads:
        return _apply_keep_drop(hydra_results, xgboost_models, active_heads)

    # XGBoost parallel: enumerate spans, run each head's model
    xgb_findings: List[Dict] = []
    cols = span_feature_columns()
    parallel = xgboost_models.get("parallel") or {}
    for head in active_heads:
        if head not in parallel:
            continue
        meta = parallel[head]
        model = meta["model"]
        label2idx = meta.get("label2idx", {})
        idx2label = meta.get("idx2label", [])
        if not idx2label:
            continue
        for start, end, span_text in enumerate_spans(text, max_span_width=max_span_width):
            feats = span_features(span_text, category=head, hydra_score=0.0)
            X = np.array([[feats[c] for c in cols]], dtype=np.float32)
            probs = model.predict_proba(X)[0]
            best_idx = int(np.argmax(probs))
            if best_idx == 0 and "O" in label2idx and label2idx["O"] == 0:
                continue
            label = idx2label[best_idx] if best_idx < len(idx2label) else "O"
            if label == "O":
                continue
            score = float(probs[best_idx])
            if score < threshold_parallel:
                continue
            xgb_findings.append({
                "category": head,
                "label": label,
                "start": start,
                "end": end,
                "span": span_text,
                "score": round(score, 4),
            })

    # Merge: concatenate Hydra + XGBoost, then dedupe overlapping same category (keep higher score)
    merged = _merge_results(hydra_results, xgb_findings, active_heads)
    # Collapse overlapping spans from different heads (e.g. PCI + Finance same span) -> one result (higher score wins)
    if cross_category_dedup and merged:
        merged = _dedupe_cross_category(merged)
    return _apply_keep_drop(merged, xgboost_models, active_heads)


def _merge_results(
    hydra: List[Dict],
    xgb_list: List[Dict],
    active_heads: Set[str],
) -> List[Dict]:
    """Merge layer: combine Hydra and XGBoost results; for overlapping same-category spans keep higher score."""
    combined = [r for r in hydra if r.get("category") in active_heads] + xgb_list
    if not combined:
        return []
    combined.sort(key=lambda x: (-x["score"], x["start"], x["end"]))
    merged: List[Dict] = []
    for r in combined:
        start, end, cat = r["start"], r["end"], r["category"]
        overlaps = False
        for m in merged:
            if m["category"] != cat:
                continue
            if start < m["end"] and end > m["start"]:
                overlaps = True
                break
        if not overlaps:
            merged.append(r)
    merged.sort(key=lambda x: (x["start"], x["end"]))
    return merged


def _dedupe_cross_category(findings: List[Dict]) -> List[Dict]:
    """
    When two different heads flag the same (or overlapping) span (e.g. PCI and Finance both
    flag "credit card"), keep only one result: the one with the higher score.
    This avoids showing the same span twice under different categories.
    """
    if not findings:
        return findings
    # Sort by score descending so we keep the highest-scoring finding for each overlapping region
    by_score = sorted(findings, key=lambda x: (-x["score"], x["start"], x["end"]))
    kept: List[Dict] = []
    for r in by_score:
        start, end = r["start"], r["end"]
        overlaps_any = False
        for m in kept:
            if start < m["end"] and end > m["start"]:
                overlaps_any = True
                break
        if not overlaps_any:
            kept.append(r)
    kept.sort(key=lambda x: (x["start"], x["end"]))
    return kept


def _apply_keep_drop(
    findings: List[Dict],
    xgboost_models: Dict[str, Any],
    active_heads: Set[str],
) -> List[Dict]:
    keep_drop = xgboost_models.get("keep_drop") or {}
    cols = span_feature_columns()
    out = []
    for f in findings:
        head = f.get("category")
        if head not in keep_drop:
            out.append(f)
            continue
        meta = keep_drop[head]
        model = meta["model"]
        feats = span_features(f["span"], category=head, hydra_score=f.get("score", 0.0))
        X = np.array([[feats[c] for c in cols]], dtype=np.float32)
        pred = model.predict(X)[0]
        if int(pred) == 1:
            out.append(f)
    return out


def run_xgboost_only(
    text: str,
    xgboost_models: Dict[str, Any],
    active_heads: Optional[Set[str]] = None,
    threshold_parallel: float = 0.5,
    max_span_width: int = 10,
    apply_keep_drop: bool = True,
    cross_category_dedup: bool = True,
) -> List[Dict]:
    """
    Run only XGBoost (no Hydra): parallel classifier for selected heads, then optional keep/drop.
    Use this when you want to use only XGBoost (e.g. only PII head) for detection.
    Returns list of {category, label, start, end, span, score}.
    """
    if active_heads is None:
        active_heads = set(xgboost_models.get("parallel", {}).keys())
    if not active_heads:
        return []

    xgb_findings: List[Dict] = []
    cols = span_feature_columns()
    parallel = xgboost_models.get("parallel") or {}
    for head in active_heads:
        if head not in parallel:
            continue
        meta = parallel[head]
        model = meta["model"]
        label2idx = meta.get("label2idx", {})
        idx2label = meta.get("idx2label", [])
        if not idx2label:
            continue
        for start, end, span_text in enumerate_spans(text, max_span_width=max_span_width):
            feats = span_features(span_text, category=head, hydra_score=0.0)
            X = np.array([[feats[c] for c in cols]], dtype=np.float32)
            probs = model.predict_proba(X)[0]
            best_idx = int(np.argmax(probs))
            if best_idx == 0 and "O" in label2idx and label2idx["O"] == 0:
                continue
            label = idx2label[best_idx] if best_idx < len(idx2label) else "O"
            if label == "O":
                continue
            score = float(probs[best_idx])
            if score < threshold_parallel:
                continue
            xgb_findings.append({
                "category": head,
                "label": label,
                "start": start,
                "end": end,
                "span": span_text,
                "score": round(score, 4),
            })

    # One span flagged by multiple heads (e.g. PCI + Finance) -> keep only higher-score result
    if cross_category_dedup and xgb_findings:
        xgb_findings = _dedupe_cross_category(xgb_findings)
    if apply_keep_drop and xgb_findings:
        xgb_findings = _apply_keep_drop(xgb_findings, xgboost_models, active_heads)
    return sorted(xgb_findings, key=lambda x: (x["start"], x["end"]))


def gate_predict(text: str, xgboost_models: Dict[str, Any]) -> int:
    """Return 1 if document is predicted sensitive, 0 otherwise. Used to skip detection when 0."""
    gate = xgboost_models.get("gate")
    if not gate:
        return 1
    from approach3.features import doc_features, doc_feature_columns
    cols = doc_feature_columns()
    feats = doc_features(text)
    X = np.array([[feats[c] for c in cols]], dtype=np.float32)
    return int(gate["model"].predict(X)[0])

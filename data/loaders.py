"""
Load training data from CSV or JSON. Validates labels against category entities.
Supports Naamapadam JSON (words + ner) natively: use existing *_train.json files directly.
"""

import json
import csv
import logging
from pathlib import Path
from typing import List, Optional, Set

from .schemas import (
    CSV_SPANS_COLUMN,
    CSV_TEXT_COLUMN,
    JSON_SPANS_KEY,
    JSON_TEXT_KEY,
    SPAN_END_KEY,
    SPAN_LABEL_KEY,
    SPAN_START_KEY,
    TEXT_COLUMN_FALLBACKS,
    Span,
    TrainingSample,
)

# Naamapadam NER tag -> Hydra entity label (so we can load existing Naamapadam JSON as-is)
NAAMAPADAM_TAG_TO_LABEL = {
    "PER": "PERSON",
    "ORG": "INTERNAL",
    "LOC": "ADDRESS",
}


def _naamapadam_words_ner_to_text_spans(words: List, ner: List) -> tuple:
    """Convert Naamapadam (words, ner) to (text, list of span dicts)."""
    if not words or len(words) != len(ner):
        return " ", []
    text = " ".join(str(w) for w in words)
    word_starts = []
    off = 0
    for w in words:
        word_starts.append(off)
        off += len(str(w)) + 1
    spans = []
    i = 0
    while i < len(ner):
        tag = ner[i]
        if not (isinstance(tag, str) and (tag.startswith("B-") or tag.startswith("I-"))):
            i += 1
            continue
        kind = tag[2:] if len(tag) > 2 else ""
        if kind not in NAAMAPADAM_TAG_TO_LABEL:
            i += 1
            continue
        label = NAAMAPADAM_TAG_TO_LABEL[kind]
        start_char = word_starts[i]
        j = i
        while j < len(ner) and ner[j] in (f"B-{kind}", f"I-{kind}"):
            j += 1
        end_char = word_starts[j - 1] + len(str(words[j - 1])) if j > 0 else start_char
        spans.append({"start": start_char, "end": end_char, "label": label})
        i = j
    return text, spans


def _parse_spans(
    spans_raw: List[dict],
    allowed_labels: Optional[Set[str]] = None,
    log_invalid: bool = True,
) -> List[Span]:
    """Parse spans; require start < end and (if allowed_labels) label in category entities."""
    logger = logging.getLogger(__name__)
    out = []
    for s in spans_raw:
        if not (isinstance(s, dict) and SPAN_START_KEY in s and SPAN_END_KEY in s and SPAN_LABEL_KEY in s):
            continue
        start, end = int(s[SPAN_START_KEY]), int(s[SPAN_END_KEY])
        if start >= end:
            if log_invalid:
                logger.debug("Skipping span with start >= end: start=%s end=%s", start, end)
            continue
        label = str(s[SPAN_LABEL_KEY]).strip()
        if allowed_labels is not None and label not in allowed_labels:
            if log_invalid:
                logger.debug("Skipping span with unknown label: %r (not in category entities)", label)
            continue
        out.append(Span(start=start, end=end, label=label))
    return out


def _allowed_entity_labels() -> Set[str]:
    """Set of entity labels allowed by category config (used for span validation)."""
    from config import get_entity_to_category
    return set(get_entity_to_category().keys())


def _item_to_sample(item: dict, allowed_labels: Optional[Set[str]] = None) -> Optional[TrainingSample]:
    """Convert a single dict to TrainingSample. Supports Hydra (text, spans) and Naamapadam (words, ner)."""
    if allowed_labels is None:
        allowed_labels = _allowed_entity_labels()
    # Naamapadam format: use existing JSON with "words" and "ner" only (no conversion file needed)
    if "words" in item and "ner" in item and isinstance(item.get("words"), list) and isinstance(item.get("ner"), list):
        text, spans_raw = _naamapadam_words_ner_to_text_spans(item["words"], item["ner"])
        if not text.strip():
            return None
        return TrainingSample(text=text, spans=_parse_spans(spans_raw, allowed_labels=allowed_labels))
    # Hydra format: text + spans
    text = ""
    for key in TEXT_COLUMN_FALLBACKS:
        if item.get(key) not in (None, ""):
            text = str(item.get(key))
            break
    spans_raw = item.get(JSON_SPANS_KEY) or item.get("entities") or []
    if isinstance(spans_raw, str):
        try:
            spans_raw = json.loads(spans_raw) if spans_raw else []
        except json.JSONDecodeError:
            spans_raw = []
    return TrainingSample(text=str(text), spans=_parse_spans(spans_raw, allowed_labels=allowed_labels))


def load_json(path: str | Path, max_samples: Optional[int] = None) -> List[TrainingSample]:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    if not raw:
        return []
    allowed = _allowed_entity_labels()
    samples = []
    # 1) Try single JSON (array or one object) - works for [{"text":...,"spans":...}, ...] or Naamapadam
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    s = _item_to_sample(item, allowed_labels=allowed)
                    if s is not None:
                        samples.append(s)
                    if max_samples is not None and len(samples) >= max_samples:
                        return samples[:max_samples]
        elif isinstance(data, dict):
            s = _item_to_sample(data, allowed_labels=allowed)
            if s is not None:
                samples.append(s)
        if samples:
            return samples[:max_samples] if max_samples is not None else samples
    except json.JSONDecodeError:
        pass
    # 2) JSONL: one JSON object per line (Hydra or Naamapadam words+ner)
    for line in raw.split("\n"):
        if max_samples is not None and len(samples) >= max_samples:
            break
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
            if isinstance(item, dict):
                s = _item_to_sample(item, allowed_labels=allowed)
                if s is not None:
                    samples.append(s)
        except json.JSONDecodeError:
            continue
    return samples


def _resolve_text_from_row(row: dict, text_column: Optional[str] = None) -> str:
    """Get text from row using text_column or first matching fallback."""
    if text_column and row.get(text_column) not in (None, ""):
        return str(row.get(text_column, "")).strip()
    for key in TEXT_COLUMN_FALLBACKS:
        if row.get(key) not in (None, ""):
            return str(row.get(key)).strip()
    return ""


def load_csv(
    path: str | Path,
    text_column: Optional[str] = None,
    spans_column: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> List[TrainingSample]:
    path = Path(path)
    spans_col = spans_column or CSV_SPANS_COLUMN
    allowed = _allowed_entity_labels()
    samples = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if max_samples is not None and len(samples) >= max_samples:
                break
            text = _resolve_text_from_row(row, text_column)
            raw = row.get(spans_col, "[]")
            if isinstance(raw, str):
                try:
                    spans_raw = json.loads(raw)
                except json.JSONDecodeError:
                    spans_raw = []
            else:
                spans_raw = raw
            samples.append(TrainingSample(text=text, spans=_parse_spans(spans_raw, allowed_labels=allowed)))
    return samples


def load_data(
    path: str | Path,
    text_column: Optional[str] = None,
    spans_column: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> List[TrainingSample]:
    """Load samples from JSON or CSV. Use max_samples to cap RAM (e.g. 100000 for large files)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        return load_json(path, max_samples=max_samples)
    if suffix == ".jsonl":
        return load_json(path, max_samples=max_samples)
    if suffix == ".csv":
        return load_csv(path, text_column=text_column, spans_column=spans_column, max_samples=max_samples)
    raise ValueError(f"Unsupported format: {suffix}. Use .json, .jsonl or .csv")

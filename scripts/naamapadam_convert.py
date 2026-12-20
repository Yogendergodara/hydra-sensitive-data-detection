"""
Convert Naamapadam NER data (words + B-I-O ner tags) to Hydra format (text + spans).
Used by run_auto_train.py for Phase 1 (all 7 heads on 11 Indic languages).

Mapping: B-PER/I-PER -> PERSON (pii), B-ORG/I-ORG -> INTERNAL (conditional), B-LOC/I-LOC -> ADDRESS (pii).
"""

import json
from pathlib import Path
from typing import List, Tuple

# NER tag to Hydra entity label (must exist in config CATEGORY_ENTITIES)
NAAMAPADAM_TAG_TO_LABEL = {
    "PER": "PERSON",   # pii
    "ORG": "INTERNAL", # conditional
    "LOC": "ADDRESS",  # pii
}


def _words_ner_to_text_and_spans(words: List[str], ner: List[str]) -> Tuple[str, List[dict]]:
    """Convert one line (words, ner) to text and list of {start, end, label} spans."""
    if not words or len(words) != len(ner):
        return " ", []
    text = " ".join(words)
    # Character start index for each word (space between words)
    word_starts = []
    off = 0
    for w in words:
        word_starts.append(off)
        off += len(w) + 1
    # Build spans from B-XXX / I-XXX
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
        end_char = word_starts[j - 1] + len(words[j - 1]) if j > 0 else start_char
        spans.append({"start": start_char, "end": end_char, "label": label})
        i = j
    return text, spans


def convert_naamapadam_file(input_path: Path) -> List[dict]:
    """Read a Naamapadam *_train.json (one JSON object per line) and return list of {text, spans} dicts."""
    out = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict) or "words" not in obj or "ner" not in obj:
                    continue
                words = obj.get("words") or []
                ner = obj.get("ner") or []
                text, spans = _words_ner_to_text_and_spans(words, ner)
                if not text.strip():
                    continue
                out.append({"text": text, "spans": spans})
            except json.JSONDecodeError:
                continue
    return out


def convert_naamapadam_one_lang(
    naamapadam_data_dir: Path,
    output_path: Path,
    lang: str,
) -> int:
    """
    Convert one language's train file to a single JSONL. Keeps each language separate (no one big file).
    Looks for naamapadam_data_dir / {lang}_IndicNER_v1.0 / {lang}_train.json
    Returns number of samples written.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subdir = naamapadam_data_dir / f"{lang}_IndicNER_v1.0"
    train_file = subdir / f"{lang}_train.json"
    if not train_file.exists():
        return 0
    samples = convert_naamapadam_file(train_file)
    with open(output_path, "w", encoding="utf-8") as out_f:
        for s in samples:
            out_f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return len(samples)


def convert_naamapadam_to_jsonl(
    naamapadam_data_dir: Path,
    output_path: Path,
    lang_dirs: List[str],
) -> int:
    """
    Convert all given language train files under naamapadam_data_dir to one JSONL.
    Each lang is e.g. 'as', 'bn', ... and we look for naamapadam_data_dir / {lang}_IndicNER_v1.0 / {lang}_train.json
    Returns total number of samples written.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(output_path, "w", encoding="utf-8") as out_f:
        for lang in lang_dirs:
            subdir = naamapadam_data_dir / f"{lang}_IndicNER_v1.0"
            train_file = subdir / f"{lang}_train.json"
            if not train_file.exists():
                continue
            samples = convert_naamapadam_file(train_file)
            for s in samples:
                out_f.write(json.dumps(s, ensure_ascii=False) + "\n")
                total += 1
    return total


# Default 11 Indic languages in Naamapadam
NAAMAPADAM_LANGS = ["as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"]

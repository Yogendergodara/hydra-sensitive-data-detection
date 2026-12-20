"""
Dataset: converts TrainingSample list to tokenized inputs and span-level targets per category.
Handles spans longer than max_span_width by labeling the first max_span_width tokens (partial label).
Supports streaming via HydraIterableDataset (no full file in RAM).
"""

import csv
import json
import logging
import random
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set

import torch
from torch.utils.data import Dataset, IterableDataset

from data import TrainingSample
from model.span_head import build_span_indices

logger = logging.getLogger(__name__)


def _build_label_to_idx(category_entities: Dict[str, List[str]]) -> Dict[str, Dict[str, int]]:
    """Per category: label -> index (0 = no-entity/O)."""
    out = {}
    for cat_id, labels in category_entities.items():
        out[cat_id] = {"O": 0}
        for idx, lab in enumerate(labels, start=1):
            out[cat_id][lab] = idx
    return out


def _char_to_token_from_offsets(offset_mapping: torch.Tensor, start_char: int, end_char: int) -> tuple:
    """Map character span [start_char, end_char) to token indices. end_char is exclusive (last char at end_char-1)."""
    if offset_mapping is None or offset_mapping.numel() == 0:
        return 0, 0
    start_char = max(0, start_char)
    end_char = max(start_char, end_char)
    last_char = end_char - 1  # span is [start, end); last character index for correct token mapping
    s_tok, e_tok = None, None
    for t in range(offset_mapping.shape[0]):
        tok_start = offset_mapping[t, 0].item()
        tok_end = offset_mapping[t, 1].item()
        if tok_start == 0 and tok_end == 0:
            continue
        if tok_start <= start_char < tok_end or (tok_start <= start_char <= tok_end):
            if s_tok is None:
                s_tok = t
        if tok_start <= last_char < tok_end or (tok_start <= last_char <= tok_end):
            e_tok = t
            if s_tok is None:
                s_tok = t
            break
    s_tok = s_tok if s_tok is not None else 0
    e_tok = e_tok if e_tok is not None else s_tok
    return s_tok, e_tok


def _sample_to_tensor_dict(
    sample: TrainingSample,
    tokenizer,
    category_entities: Dict[str, List[str]],
    max_length: int,
    max_span_width: int,
    label_to_idx: Dict[str, Dict[str, int]],
    entity_to_cat: Dict[str, str],
) -> Dict[str, torch.Tensor]:
    """Convert one TrainingSample to the same dict as HydraDataset.__getitem__. Used by map and iterable datasets."""
    enc = tokenizer(
        sample.text,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].squeeze(0)
    attention_mask = enc["attention_mask"].squeeze(0)
    offset_mapping = enc.get("offset_mapping")
    if offset_mapping is not None:
        offset_mapping = offset_mapping.squeeze(0)
    seq_len = (input_ids != tokenizer.pad_token_id).sum().item()
    if seq_len <= 0:
        seq_len = input_ids.shape[0]
    span_starts, span_ends = build_span_indices(seq_len, max_span_width, torch.device("cpu"))
    span_starts = span_starts.squeeze(0)
    span_ends = span_ends.squeeze(0)
    N = span_starts.shape[0]
    targets: Dict[str, torch.Tensor] = {}
    for cat_id in category_entities:
        targets[cat_id] = torch.zeros(N, dtype=torch.long)
    if offset_mapping is not None and sample.spans:
        for span in sample.spans:
            label = span.label
            if label not in entity_to_cat:
                continue
            cat_id = entity_to_cat[label]
            if cat_id not in label_to_idx:
                continue
            lab_idx = label_to_idx[cat_id].get(label, 0)
            if lab_idx == 0:
                continue
            s_tok, e_tok = _char_to_token_from_offsets(offset_mapping, span.start, span.end)
            s_tok = min(max(0, s_tok), seq_len - 1)
            e_tok = min(max(0, e_tok), seq_len - 1)
            if s_tok > e_tok:
                e_tok, s_tok = s_tok, e_tok
            span_width = e_tok - s_tok + 1
            if span_width > max_span_width:
                e_tok = min(s_tok + max_span_width - 1, seq_len - 1)
            for i in range(N):
                if span_starts[i].item() == s_tok and span_ends[i].item() == e_tok:
                    targets[cat_id][i] = lab_idx
                    break
    out = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "span_starts": span_starts,
        "span_ends": span_ends,
    }
    for cat_id, t in targets.items():
        out[f"target_{cat_id}"] = t
    return out


class HydraDataset(Dataset):
    """
    Each item: input_ids, attention_mask, and per-category span targets.
    Targets: (N_spans,) with values in [0, num_entities] where 0 = no entity.
    """

    def __init__(
        self,
        samples: List[TrainingSample],
        tokenizer,
        category_entities: Dict[str, List[str]],
        max_length: int = 256,
        max_span_width: int = 8,
        heads_to_train: Optional[List[str]] = None,
    ):
        self.samples = samples
        self.tokenizer = tokenizer
        self.category_entities = category_entities
        self.max_length = max_length
        self.max_span_width = max_span_width
        self.label_to_idx = _build_label_to_idx(category_entities)
        # When heads_to_train is set, map each label to the first matching head (so same label in multiple heads works per-run).
        self.entity_to_cat = {}
        order = heads_to_train if heads_to_train else list(category_entities.keys())
        for cid in order:
            if cid not in category_entities:
                continue
            for lab in category_entities[cid]:
                if lab not in self.entity_to_cat:
                    self.entity_to_cat[lab] = cid

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return _sample_to_tensor_dict(
            self.samples[idx],
            self.tokenizer,
            self.category_entities,
            self.max_length,
            self.max_span_width,
            self.label_to_idx,
            self.entity_to_cat,
        )


class HydraIterableDataset(IterableDataset):
    """
    Stream samples from JSONL or CSV without loading the full file into RAM.
    - .json: JSONL (one JSON object per line) or a single line that is a JSON array of objects.
    - .csv: standard CSV with text/spans columns.
    Optionally shuffles with a buffer (shuffle_buffer_size). No validation split.
    """

    def __init__(
        self,
        path: str | Path,
        tokenizer,
        category_entities: Dict[str, List[str]],
        max_length: int = 256,
        max_span_width: int = 8,
        text_column: Optional[str] = None,
        spans_column: Optional[str] = None,
        shuffle_buffer_size: int = 10000,
        heads_to_train: Optional[List[str]] = None,
    ):
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.category_entities = category_entities
        self.max_length = max_length
        self.max_span_width = max_span_width
        self.text_column = text_column or "text"
        self.spans_column = spans_column or "spans"
        self.shuffle_buffer_size = max(0, shuffle_buffer_size)
        self.label_to_idx = _build_label_to_idx(category_entities)
        self.entity_to_cat = {}
        order = heads_to_train if heads_to_train else list(category_entities.keys())
        for cid in order:
            if cid not in category_entities:
                continue
            for lab in category_entities[cid]:
                if lab not in self.entity_to_cat:
                    self.entity_to_cat[lab] = cid

    def _iter_jsonl(self) -> Iterator[TrainingSample]:
        from data.loaders import _allowed_entity_labels, _item_to_sample
        allowed = _allowed_entity_labels()
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    if isinstance(item, dict):
                        s = _item_to_sample(item, allowed_labels=allowed)
                        if s is not None:
                            yield s
                    elif isinstance(item, list):
                        # Single line = whole file as JSON array [{...}, ...] (streaming supports both JSONL and single-array .json)
                        for sub in item:
                            if isinstance(sub, dict):
                                s = _item_to_sample(sub, allowed_labels=allowed)
                                if s is not None:
                                    yield s
                except json.JSONDecodeError:
                    continue

    def _iter_csv(self) -> Iterator[TrainingSample]:
        from data.loaders import _allowed_entity_labels, _parse_spans, _resolve_text_from_row
        from data.schemas import CSV_SPANS_COLUMN
        allowed = _allowed_entity_labels()
        spans_col = self.spans_column or CSV_SPANS_COLUMN
        with open(self.path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                text = _resolve_text_from_row(row, self.text_column)
                raw = row.get(spans_col, "[]")
                if isinstance(raw, str):
                    try:
                        spans_raw = json.loads(raw)
                    except json.JSONDecodeError:
                        spans_raw = []
                else:
                    spans_raw = raw
                yield TrainingSample(text=text, spans=_parse_spans(spans_raw, allowed_labels=allowed))

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        suffix = self.path.suffix.lower()
        if suffix in (".json", ".jsonl"):
            sample_iter = self._iter_jsonl()
        elif suffix == ".csv":
            sample_iter = self._iter_csv()
        else:
            raise ValueError(f"Streaming only supports .json / .jsonl or .csv, got {suffix}")
        buf: List[Dict[str, torch.Tensor]] = []
        for sample in sample_iter:
            d = _sample_to_tensor_dict(
                sample,
                self.tokenizer,
                self.category_entities,
                self.max_length,
                self.max_span_width,
                self.label_to_idx,
                self.entity_to_cat,
            )
            if self.shuffle_buffer_size <= 0:
                yield d
                continue
            buf.append(d)
            if len(buf) >= self.shuffle_buffer_size:
                random.shuffle(buf)
                for x in buf:
                    yield x
                buf = []
        random.shuffle(buf)
        for x in buf:
            yield x


def collate_hydra(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Collate so that we pad span indices to max N_spans in batch."""
    if not batch:
        raise ValueError("collate_hydra received empty batch; check DataLoader/sampler.")
    keys = list(batch[0].keys())
    max_n = max(b["span_starts"].shape[0] for b in batch)
    device = batch[0]["input_ids"].device

    out = {}
    for k in keys:
        if k in ("input_ids", "attention_mask"):
            out[k] = torch.stack([b[k] for b in batch])
        elif k == "span_starts":
            padded = []
            for b in batch:
                n = b["span_starts"].shape[0]
                pad = torch.zeros(max_n - n, dtype=b["span_starts"].dtype, device=device)
                padded.append(torch.cat([b["span_starts"], pad]))
            out[k] = torch.stack(padded)
        elif k == "span_ends":
            padded = []
            for b in batch:
                n = b["span_ends"].shape[0]
                pad = torch.zeros(max_n - n, dtype=b["span_ends"].dtype, device=device)
                padded.append(torch.cat([b["span_ends"], pad]))
            out[k] = torch.stack(padded)
        elif k.startswith("target_"):
            padded = []
            for b in batch:
                n = b[k].shape[0]
                pad = torch.full((max_n - n,), -1, dtype=b[k].dtype, device=device)
                padded.append(torch.cat([b[k], pad]))
            out[k] = torch.stack(padded)
    return out

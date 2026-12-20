"""
Detection: run Hydra with selected heads, decode span logits to entity list.
Returns which entities are detected with category, label, span, and score.
Uses sliding-window chunking for long text so the full document is scanned (no truncation drop).
"""

import torch
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from transformers import AutoTokenizer

from config import CATEGORY_ENTITIES, CATEGORY_IDS
from model import HydraModel
from model.hydra_model import FIXED_CATEGORY_IDS


class HydraDetector:
    """
    Load Hydra checkpoint and run inference. One backbone + 7 fixed heads;
    we validate the checkpoint has exactly those heads (no runtime head creation).
    """

    def __init__(self, model_dir: str | Path, device: Optional[torch.device] = None):
        self.model_dir = Path(model_dir)
        # Use NVIDIA GPU when available (PyTorch uses CUDA); else CPU
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None
        self._load()

    def _load(self) -> None:
        ckpt = torch.load(self.model_dir / "hydra.pt", map_location="cpu", weights_only=True)
        config = ckpt["config"]
        ckpt_cats = set(config.get("category_entities", {}).keys())
        fixed = set(FIXED_CATEGORY_IDS)
        if ckpt_cats != fixed:
            raise ValueError(
                f"This checkpoint has heads {sorted(ckpt_cats)}; Hydra uses exactly the 7 fixed heads "
                f"{sorted(fixed)}. Heads are not created at runtime. Re-train or use a compatible checkpoint."
            )
        encoder_name = config.get("encoder_name") or ""
        if encoder_name and not Path(encoder_name).exists():
            root = Path(__file__).resolve().parent.parent
            short = encoder_name.split("/")[-1] if "/" in encoder_name else encoder_name
            local = root / "downloaded_models" / short
            if local.is_dir() and (local / "config.json").exists():
                encoder_name = str(local)
        hidden_size = config.get("hidden_size")
        if hidden_size is None:
            raise ValueError(
                "Checkpoint missing 'hidden_size' in config. Use a checkpoint saved by this trainer (768 or 1024)."
            )
        self.model = HydraModel(
            encoder_name=encoder_name,
            category_entities=config["category_entities"],
            hidden_size=hidden_size,
            max_span_width=config.get("max_span_width", 8),
            dropout=config.get("dropout", 0.1),
            strict_heads=True,
        )
        self.model.load_state_dict(ckpt["model_state"], strict=True)
        self.model.to(self.device)
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        # Use same max_length as training for consistent chunk size (default 512 for old checkpoints)
        self.max_length = config.get("max_length", 512)
        # Overlap between consecutive chunks (tokens) so entities at boundaries are not missed
        self.chunk_overlap = getattr(self, "chunk_overlap", min(64, self.max_length // 2))

    def detect(
        self,
        text: str,
        active_heads: Optional[Set[str]] = None,
        threshold: float = 0.5,
        max_span_width: Optional[int] = None,
        use_sliding_window: bool = True,
    ) -> List[Dict]:
        """
        Run detection on text. Scans the full text using sliding-window chunks when long
        (use_sliding_window=True) so no part is dropped. Returns list of {
            "category": str,
            "label": str,
            "start": int (char),
            "end": int (char),
            "span": str,
            "score": float,
        }
        """
        if active_heads is None:
            active_heads = set(CATEGORY_IDS)
        max_w = max_span_width or self.model.max_span_width

        chunks = self._tokenize_and_chunk(text, use_sliding_window=use_sliding_window)
        all_results: List[Dict] = []
        for input_ids, attention_mask, offset_mapping in chunks:
            seq_len = int(attention_mask.sum().item())
            if seq_len <= 0:
                continue
            span_starts, span_ends = self._get_span_indices(seq_len, max_w)
            span_starts = span_starts.to(self.device)
            span_ends = span_ends.to(self.device)

            with torch.no_grad():
                logits_per_head = self.model(
                    input_ids=input_ids.to(self.device),
                    attention_mask=attention_mask.to(self.device),
                    active_heads=active_heads,
                    span_starts=span_starts,
                    span_ends=span_ends,
                )

            for cat_id, logits in logits_per_head.items():
                head = self.model.heads[cat_id]
                labels = head.get_entity_labels()
                probs = torch.softmax(logits, dim=-1)
                B, N, C = probs.shape
                for idx in range(N):
                    if idx >= span_starts.shape[1]:
                        break
                    best = probs[0, idx].argmax().item()
                    if best == 0:
                        continue
                    score = probs[0, idx, best].item()
                    if score < threshold:
                        continue
                    label = labels[best - 1]
                    s_tok = span_starts[0, idx].item()
                    e_tok = span_ends[0, idx].item()
                    start_char, end_char = self._token_to_char(offset_mapping, s_tok, e_tok)
                    span_text = text[start_char:end_char]
                    if not span_text.strip():
                        continue
                    all_results.append({
                        "category": cat_id,
                        "label": label,
                        "start": start_char,
                        "end": end_char,
                        "span": span_text,
                        "score": round(score, 4),
                    })

        # Merge overlapping duplicates from chunk boundaries (keep higher score)
        results = self._merge_overlapping_spans(all_results)
        results.sort(key=lambda x: (x["start"], x["end"]))
        return results

    def embed(
        self,
        texts: List[str],
        pooling: str = "mean",
    ) -> List[List[float]]:
        """
        Use the encoder only (no heads) to get embeddings for RAG. One vector per input text.
        pooling: "mean" = mean over non-padding tokens; "cls" = first token ([CLS]).
        """
        if not texts:
            return []
        pooling = (pooling or "mean").strip().lower()
        if pooling not in ("mean", "cls"):
            pooling = "mean"
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        with torch.no_grad():
            hidden = self.model.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        # hidden: (B, L, H)
        if pooling == "cls":
            # (B, H)
            vectors = hidden[:, 0, :]
        else:
            # mean over non-pad
            mask = attention_mask.unsqueeze(-1).float()
            vectors = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        vectors = vectors.cpu().float().numpy()
        return [v.tolist() for v in vectors]

    def _tokenize_and_chunk(
        self,
        text: str,
        use_sliding_window: bool = True,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Tokenize full text; if longer than max_length and use_sliding_window, split into
        overlapping chunks. Each element: (input_ids, attention_mask, offset_mapping) on CPU.
        """
        enc = self.tokenizer(
            text,
            return_offsets_mapping=True,
            truncation=False,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        offset_mapping = enc["offset_mapping"].squeeze(0)
        L = input_ids.shape[0]
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        if not use_sliding_window or L <= self.max_length:
            # Single chunk: pad/truncate to max_length for consistency
            if L < self.max_length:
                pad_len = self.max_length - L
                input_ids = torch.cat([
                    input_ids,
                    torch.full((pad_len,), pad_id, dtype=input_ids.dtype),
                ], dim=0)
                offset_mapping = torch.cat([
                    offset_mapping,
                    torch.zeros(pad_len, 2, dtype=offset_mapping.dtype),
                ], dim=0)
                attention_mask = torch.cat([
                    torch.ones(L, dtype=torch.long),
                    torch.zeros(pad_len, dtype=torch.long),
                ], dim=0)
            else:
                input_ids = input_ids[:self.max_length]
                offset_mapping = offset_mapping[:self.max_length]
                attention_mask = torch.ones(self.max_length, dtype=torch.long)
            return [(
                input_ids.unsqueeze(0),
                attention_mask.unsqueeze(0),
                offset_mapping,
            )]

        # Sliding window: stride = max_length - overlap
        stride = max(1, self.max_length - self.chunk_overlap)
        out = []
        start = 0
        while start < L:
            end = min(start + self.max_length, L)
            chunk_ids = input_ids[start:end]
            chunk_off = offset_mapping[start:end]
            chunk_len = chunk_ids.shape[0]
            if chunk_len < self.max_length:
                pad_len = self.max_length - chunk_len
                chunk_ids = torch.cat([
                    chunk_ids,
                    torch.full((pad_len,), pad_id, dtype=chunk_ids.dtype),
                ], dim=0)
                chunk_off = torch.cat([
                    chunk_off,
                    torch.zeros(pad_len, 2, dtype=chunk_off.dtype),
                ], dim=0)
                attention_mask = torch.cat([
                    torch.ones(chunk_len, dtype=torch.long),
                    torch.zeros(pad_len, dtype=torch.long),
                ], dim=0)
            else:
                attention_mask = torch.ones(self.max_length, dtype=torch.long)
            out.append((
                chunk_ids.unsqueeze(0),
                attention_mask.unsqueeze(0),
                chunk_off,
            ))
            if end >= L:
                break
            start += stride
        return out

    def _merge_overlapping_spans(self, results: List[Dict]) -> List[Dict]:
        """When two spans overlap (same category/label), keep the one with higher score."""
        if not results:
            return results
        # Process by descending score so we prefer keeping higher-scoring spans
        by_score = sorted(results, key=lambda x: (-x["score"], x["start"], x["end"]))
        merged: List[Dict] = []
        for r in by_score:
            start, end, cat, label = r["start"], r["end"], r["category"], r["label"]
            overlaps = False
            for m in merged:
                if m["category"] != cat or m["label"] != label:
                    continue
                if start < m["end"] and end > m["start"]:
                    overlaps = True
                    break
            if not overlaps:
                merged.append(r)
        return merged

    def _get_span_indices(self, seq_len: int, max_span_width: int):
        from model.span_head import build_span_indices
        return build_span_indices(seq_len, max_span_width, self.device)

    def _token_to_char(self, offset_mapping: torch.Tensor, s_tok: int, e_tok: int) -> tuple:
        if offset_mapping is None or offset_mapping.shape[0] == 0:
            return 0, 0
        s_tok = min(max(0, s_tok), offset_mapping.shape[0] - 1)
        e_tok = min(max(0, e_tok), offset_mapping.shape[0] - 1)
        start_char = offset_mapping[s_tok, 0].item()
        end_char = offset_mapping[e_tok, 1].item()
        return int(start_char), int(end_char)

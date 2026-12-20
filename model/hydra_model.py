"""
Hydra model: single encoder (SLM/backbone) + exactly 7 span heads (one per category).
Heads are NOT created at runtime: they are fixed from config (pii, pci, phi, finance, conditional, secrets, custom).
All heads connect to the same encoder output; hidden_size is identical everywhere.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Set, Tuple

from .encoder import EncoderBackbone
from .span_head import SpanHead, build_span_indices

# Fixed 7 categories: we never create or remove heads at runtime
FIXED_CATEGORY_IDS = ("pii", "pci", "phi", "finance", "conditional", "secrets", "custom")


class HydraModel(nn.Module):
    """
    One encoder (backbone) + exactly 7 span heads. Heads are built from category_entities
    only for FIXED_CATEGORY_IDS; no dynamic head creation.
    """

    def __init__(
        self,
        encoder_name: str,
        category_entities: Dict[str, List[str]],
        hidden_size: Optional[int] = None,
        max_span_width: int = 8,
        dropout: float = 0.1,
        encoder: Optional[nn.Module] = None,
        strict_heads: bool = True,
    ):
        super().__init__()
        if encoder is not None:
            self.encoder = encoder
        else:
            self.encoder = EncoderBackbone(encoder_name)
        encoder_hidden = self.encoder.hidden_size
        self.hidden_size = hidden_size if hidden_size is not None else encoder_hidden
        if self.hidden_size != encoder_hidden:
            raise ValueError(
                f"hidden_size {self.hidden_size} must match encoder hidden_size {encoder_hidden} "
                "so that span heads connect properly. Use same model family/size."
            )

        # Only the fixed 7 heads; no runtime head creation
        allowed = set(FIXED_CATEGORY_IDS)
        if strict_heads and set(category_entities.keys()) != allowed:
            raise ValueError(
                f"category_entities must have exactly the 7 fixed heads: {sorted(allowed)}. "
                f"Got: {sorted(category_entities.keys())}. Heads are not created at runtime."
            )
        self.category_entities = {k: list(v) for k, v in category_entities.items() if k in allowed}
        self.max_span_width = max_span_width
        self.heads = nn.ModuleDict()
        for cat_id in FIXED_CATEGORY_IDS:
            labels = self.category_entities.get(cat_id)
            if not labels:
                raise ValueError(
                    f"category_entities must include non-empty labels for fixed head '{cat_id}'."
                )
            self.heads[cat_id] = SpanHead(
                hidden_size=self.hidden_size,
                entity_labels=labels,
                max_span_width=max_span_width,
                dropout=dropout,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        active_heads: Optional[Set[str]] = None,
        span_starts: Optional[torch.Tensor] = None,
        span_ends: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        active_heads: which category heads to run (None = all).
        span_starts, span_ends: (B, N) optional; if None, all valid spans are built per batch item.
        Returns: dict category_id -> (B, N_spans, num_entities) logits.
        """
        B, L = input_ids.shape
        # Backbone: single encoder output (B, L, H); same H used by all span heads
        token_embeddings = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = token_embeddings.contiguous().float()  # (B, L, H), ensure dtype/layout for heads

        heads_to_run = active_heads if active_heads is not None else set(self.heads.keys())

        if span_starts is None or span_ends is None:
            # Use effective (non-padding) length so we don't build tens of thousands of spans over [PAD] tokens
            effective_len = int(attention_mask.sum(dim=1).min().clamp(min=1).item())
            span_starts, span_ends = build_span_indices(effective_len, self.max_span_width, input_ids.device)
            span_starts = span_starts.expand(B, -1)
            span_ends = span_ends.expand(B, -1)

        out: Dict[str, torch.Tensor] = {}
        for cat_id, head in self.heads.items():
            if cat_id not in heads_to_run:
                continue
            out[cat_id] = head(token_embeddings, span_starts, span_ends)
        return out

    def get_encoder_hidden_size(self) -> int:
        return self.encoder.hidden_size

    def get_entity_labels_for_head(self, category_id: str) -> List[str]:
        head = self.heads.get(category_id)
        if head is None:
            return []
        return head.get_entity_labels()

    def get_trainable_parameters(
        self, train_encoder: bool, heads_to_train: Set[str]
    ) -> List[torch.nn.Parameter]:
        """Set requires_grad by encoder/head and return only trainable parameters (for optimizer)."""
        for name, p in self.named_parameters():
            if name.startswith("encoder."):
                p.requires_grad = train_encoder
            else:
                head_name = name.split(".")[1] if "heads." in name else ""
                p.requires_grad = head_name in heads_to_train
        return [p for p in self.parameters() if p.requires_grad]

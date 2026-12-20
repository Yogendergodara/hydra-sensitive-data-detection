"""
Span head: takes encoder context (B, L, H) and produces span-level scores for entity labels.
All heads use the same hidden_size as the encoder so they connect without projection.
"""

import torch
import torch.nn as nn
from typing import List, Tuple

# Default max span width; must match config
DEFAULT_MAX_SPAN_WIDTH = 8


class SpanHead(nn.Module):
    """
    One span head per category. Uses start/end token representation (marker-style)
    and projects to span vector of size hidden_size, then scores vs entity embeddings.
    All dimensions use hidden_size so no mismatch when connected to encoder.
    """

    def __init__(
        self,
        hidden_size: int,
        entity_labels: List[str],
        max_span_width: int = DEFAULT_MAX_SPAN_WIDTH,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.entity_labels = list(entity_labels)
        self.num_entities = len(self.entity_labels)
        # num_classes = O (no entity) + entity labels; index 0 = O, 1..num_entities = entities
        self.num_classes = self.num_entities + 1
        self.max_span_width = max_span_width

        # Span representation: start + end token -> span vector (same hidden_size, matches backbone)
        self.start_proj = nn.Linear(hidden_size, hidden_size)
        self.end_proj = nn.Linear(hidden_size, hidden_size)
        self.span_combine = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Label embeddings: index 0 = O (no entity), 1..num_entities = entity labels
        self.entity_embeddings = nn.Parameter(torch.randn(1, self.num_classes, hidden_size) * 0.02)
        self.scale = hidden_size ** (-0.5)

    def forward(
        self,
        token_embeddings: torch.Tensor,
        span_starts: torch.Tensor,
        span_ends: torch.Tensor,
    ) -> torch.Tensor:
        """
        token_embeddings: (B, L, H) from backbone encoder
        span_starts, span_ends: (B, N_spans) token indices in [0, L-1]
        Returns: (B, N_spans, num_classes) logits with index 0 = O, 1..num_entities = entity labels
        """
        # Match backbone dtype so connection has no mismatch
        token_embeddings = token_embeddings.to(dtype=next(self.parameters()).dtype)
        B, L, H = token_embeddings.shape
        N = span_starts.shape[1]
        # Clamp indices to valid range [0, L-1] for safe gather
        start_idx = span_starts.unsqueeze(-1).expand(-1, -1, H).clamp(0, max(0, L - 1))
        end_idx = span_ends.unsqueeze(-1).expand(-1, -1, H).clamp(0, max(0, L - 1))

        start_feat = self.start_proj(token_embeddings)   # (B, L, H)
        end_feat = self.end_proj(token_embeddings)       # (B, L, H)
        start_repr = torch.gather(start_feat, 1, start_idx)  # (B, N, H)
        end_repr = torch.gather(end_feat, 1, end_idx)        # (B, N, H)

        span_repr = self.span_combine(torch.cat([start_repr, end_repr], dim=-1))  # (B, N, H)

        entity_emb = self.entity_embeddings.expand(B, -1, -1)  # (B, num_classes, H)
        logits = torch.bmm(span_repr, entity_emb.transpose(1, 2)) * self.scale  # (B, N, num_classes)
        return logits

    def get_entity_labels(self) -> List[str]:
        return self.entity_labels


def build_span_indices(seq_len: int, max_span_width: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build all valid (start, end) span indices for sequence length seq_len.
    Returns span_starts, span_ends each (1, N_spans) for use in head.
    """
    starts = []
    ends = []
    for start in range(seq_len):
        for w in range(1, min(max_span_width + 1, seq_len - start + 1)):
            end = start + w - 1
            starts.append(start)
            ends.append(end)
    if not starts:
        return (
            torch.zeros(1, 0, dtype=torch.long, device=device),
            torch.zeros(1, 0, dtype=torch.long, device=device),
        )
    return (
        torch.tensor([starts], dtype=torch.long, device=device),
        torch.tensor([ends], dtype=torch.long, device=device),
    )

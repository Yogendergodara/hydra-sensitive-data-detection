"""
Shared encoder (backbone/SLM): loads HuggingFace model and returns token embeddings.
Hidden size is read from the model config so span heads can use the same size.
Supports local path (offline) so training does not download from the network.
"""

import torch
import torch.nn as nn
from pathlib import Path
from transformers import AutoModel, AutoConfig


class EncoderBackbone(nn.Module):
    """
    Wraps a HuggingFace encoder. Output shape: (batch_size, seq_len, hidden_size).
    Use only models with consistent hidden_size (e.g. 768 or 1024) so span heads connect properly.
    model_name: HuggingFace id (e.g. google/muril-large-cased) or local path (e.g. downloaded_models/muril-large-cased).
    """

    def __init__(self, model_name: str):
        super().__init__()
        self.model_name = model_name
        local = Path(model_name).exists()
        self.config = AutoConfig.from_pretrained(model_name, local_files_only=local)
        self.hidden_size = getattr(self.config, "hidden_size", self.config.hidden_size)
        try:
            self.encoder = AutoModel.from_pretrained(
                model_name, dtype=torch.float32, local_files_only=local
            )
        except TypeError:
            try:
                self.encoder = AutoModel.from_pretrained(
                    model_name, torch_dtype=torch.float32, local_files_only=local
                )
            except TypeError:
                self.encoder = AutoModel.from_pretrained(model_name, local_files_only=local)
        # Ensure float32 for span heads
        self.encoder = self.encoder.float()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        input_ids: (B, L), attention_mask: (B, L)
        Returns: (B, L, hidden_size) last_hidden_state
        """
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Ensure float32 for downstream span heads (avoid Half vs Float matmul)
        return out.last_hidden_state.float()

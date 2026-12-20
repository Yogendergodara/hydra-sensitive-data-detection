"""
Model configuration for Hydra: single encoder + multiple span heads.
CRITICAL: Encoder and all span heads must use the SAME hidden_size (e.g. 768 or 1024)
to connect properly with no dimension mismatch.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Supported encoder model families with their hidden_size (use same size for all).
# One backbone + 7 heads: encoder must output (B, L, hidden_size); use same family/size.
# GLiNER-style models: many use BERT (768) or DeBERTa (768). Use the base encoder id from the model card
# (e.g. uddchar/gliner_pii_detection_multilangaule_vi may point to a BERT encoder; try that id or the model id if AutoModel supports it).
ENCODER_PRESETS: Dict[str, int] = {
    "bert-base-uncased": 768,
    "bert-large-uncased": 1024,
    "microsoft/deberta-v3-base": 768,
    "microsoft/deberta-v3-small": 384,
    "microsoft/deberta-v3-large": 1024,
    "roberta-base": 768,
    "roberta-large": 1024,
    "distilbert-base-uncased": 768,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    # GLiNER PII/multilingual often use BERT 768; use base encoder from model card if different
    "uddchar/gliner_pii_detection_multilangaule_vi": 768,
    # Multilingual / Indic: mdeberta-v3-large does not exist on HF.
    "microsoft/mdeberta-v3-base": 768,  # Optional; default is MuRIL Large.
    "ai4bharat/indic-bert": 768,        # 12 Indic languages + English
    # MuRIL: best for Indian languages + contextual understanding (17 Indic langs)
    "google/muril-base-cased": 768,
    "google/muril-large-cased": 1024,   # Best accuracy for Indic NER; use hidden_size=1024
}


@dataclass
class HydraModelConfig:
    """Configuration for Hydra: one encoder, multiple category span heads."""

    # Encoder (backbone/SLM) - must match one of ENCODER_PRESETS or custom with same hidden_size
    # Use a local folder path (e.g. d:/my_models/offline_backbone) for offline-only; no download.
    encoder_name: str = "google/muril-large-cased"  # MuRIL Large: best Indic; run scripts/download_default_model.py for offline
    hidden_size: int = 1024  # Must equal encoder's hidden_size (muril-large-cased = 1024)

    # Which category heads are enabled (trainable / used in inference)
    enabled_heads: List[str] = field(
        default_factory=lambda: ["pii", "pci", "phi", "finance", "conditional", "secrets", "custom"]
    )

    # Span head settings (all heads use same hidden_size)
    max_span_width: int = 8
    dropout: float = 0.1

    # Training: optimizer (AdamW), gradient descent, loss (CE weighted/balanced/entity-only), LR scheduler
    learning_rate: float = 2e-5  # used for encoder (and for all params if head_learning_rate is None)
    head_learning_rate: Optional[float] = None  # if set, heads use this (e.g. 1e-3); encoder uses learning_rate
    warmup_ratio: float = 0.1  # fraction of total steps for LR warmup; works for both small and huge datasets
    lr_scheduler: str = "linear"  # "linear" | "cosine" | "plateau" | "none" — plateau uses val loss to reduce LR
    batch_size: int = 8
    max_length: int = 256
    num_epochs: int = 3
    gradient_accumulation_steps: int = 1  # Effective batch = batch_size * this; use >1 to simulate larger batch without OOM
    num_workers: int = 0    # DataLoader workers; use 2–4 for large datasets so GPU stays busy (0 = main process only)
    max_samples: Optional[int] = None  # Cap samples in RAM (JSONL/CSV); None = load all
    use_streaming: bool = False  # Stream from file (no full load); no validation when True
    stream_shuffle_buffer: int = 10000  # Shuffle buffer size when streaming (0 = no shuffle)
    stream_estimated_steps: Optional[int] = None  # When streaming, estimated steps per epoch for LR scheduler (default 50000)
    verbose: bool = True   # terminal epoch logs; False = quiet (UI still gets progress)
    use_amp: bool = False # mixed precision for faster GPU training
    entity_class_weight: float = 2.0  # weight for entity (non-O) classes; 1.0 = no reweight. Use >1 so P/R/F1 learn.
    use_balanced_ce: bool = False  # if True and entity_class_weight<=1, use per-batch inverse-freq CE (_ce_balanced); else _ce_weighted

    # Reproducibility
    seed: int = 42  # torch, random, numpy (if available) for reproducible training

    # Validation and best-model (for a more robust model)
    val_ratio: float = 0.15  # 0 = no validation; e.g. 0.15 = 15% held out for validation
    min_val_samples: int = 5  # If val set has fewer samples, best/early-stop use train metrics (avoids tiny val noise)
    early_stopping_patience: int = 3  # stop if no improvement for this many epochs; 0 = disabled
    save_best_by: str = "f1"  # "f1" or "loss" — which metric to use for best checkpoint (higher f1 better, lower loss better)
    save_best_to_disk: bool = True  # If True, save best checkpoint to disk (best.pt) instead of RAM; reduces peak memory

    def ensure_hidden_size_match(self, encoder_hidden_size: int) -> None:
        """Ensure config.hidden_size matches encoder; fix or raise."""
        if self.hidden_size != encoder_hidden_size:
            self.hidden_size = encoder_hidden_size

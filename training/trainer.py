"""
Train Hydra model: train selected heads (individual or combined).
One backbone + all selected heads trained together (balanced). Fast: optional AMP, minimal logging.
"""

import json
import os
import random
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer

try:
    import torch_directml
    dml_available = True
    dml_device = torch_directml.device()
except ImportError:
    dml_available = False
    dml_device = None

# Reduce HuggingFace log noise during load (only first time)
def _quiet_transformers():
    try:
        import transformers.utils.logging as tlog
        tlog.set_verbosity_error()
    except Exception:
        pass

from config import CATEGORY_ENTITIES, CATEGORY_IDS
from config.model_config import HydraModelConfig
from data import load_data
from data.dataset import HydraDataset, HydraIterableDataset, collate_hydra
from model import HydraModel

# Reproducible train/val split
_SPLIT_SEED = 42


def _resolve_encoder_to_local(encoder_name: str) -> str:
    """Prefer local encoder path so continuing from pretrained works offline (no internet)."""
    if not encoder_name or not encoder_name.strip():
        return encoder_name
    name = encoder_name.strip()
    if Path(name).exists():
        return name
    root = Path(__file__).resolve().parent.parent
    downloaded = root / "downloaded_models"
    short = name.split("/")[-1] if "/" in name else name
    local = downloaded / short
    if local.is_dir() and (local / "config.json").exists():
        return str(local)
    return name


class HydraTrainer:
    """
    Train encoder + selected heads. When training "combined", all selected heads get gradients.
    When training "individual", only the chosen head(s) get gradients (encoder can be frozen or not).
    """

    def __init__(
        self,
        config: HydraModelConfig,
        train_path: str,
        output_dir: str,
        heads_to_train: Optional[List[str]] = None,
        train_encoder: bool = True,
        text_column: Optional[str] = None,
        spans_column: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int, float, Dict], None]] = None,
        pretrained_model_dir: Optional[str] = None,  # if set, load model + tokenizer from here (continue training)
    ):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Train all heads by default; encoder is always trainable unless explicitly frozen
        self.heads_to_train = set(heads_to_train or config.enabled_heads or CATEGORY_IDS)
        self.train_encoder = train_encoder
        self.verbose = getattr(config, "verbose", True)

        use_streaming = getattr(config, "use_streaming", False)
        max_samples = getattr(config, "max_samples", None)

        _quiet_transformers()
        pretrained_dir = Path(pretrained_model_dir) if pretrained_model_dir else None
        if pretrained_dir is not None and (pretrained_dir / "hydra.pt").exists():
            # Continue training from a previously saved Hydra model (same architecture)
            ckpt_path = pretrained_dir / "hydra.pt"
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            ckpt_config = ckpt.get("config", {})
            self.tokenizer = AutoTokenizer.from_pretrained(str(pretrained_dir))
            encoder_name = _resolve_encoder_to_local(
                ckpt_config.get("encoder_name", config.encoder_name)
            )
            category_entities = ckpt_config.get("category_entities", CATEGORY_ENTITIES)
            self.model = HydraModel(
                encoder_name=encoder_name,
                category_entities=category_entities,
                hidden_size=ckpt_config.get("hidden_size"),
                max_span_width=ckpt_config.get("max_span_width", config.max_span_width),
                dropout=ckpt_config.get("dropout", config.dropout),
            )
            state = ckpt.get("model_state", {})
            self.model.load_state_dict(state, strict=True)
            self.config.ensure_hidden_size_match(self.model.get_encoder_hidden_size())
            # Keep config in sync with loaded model so _save() persists correct encoder_name (local path = offline)
            if hasattr(self.config, "encoder_name"):
                self.config.encoder_name = encoder_name
            if hasattr(self.config, "max_length"):
                self.config.max_length = ckpt_config.get("max_length", self.config.max_length)
            if self.verbose:
                print(f"[Hydra] Loaded pretrained model from {pretrained_dir} (continue training)")
        else:
            # Train from scratch (base encoder + new heads). Use local path only when path exists (offline).
            encoder_path = Path(config.encoder_name)
            local_only = encoder_path.exists()
            if local_only and self.verbose:
                print(f"[Hydra] Loading encoder and tokenizer from local path only (no download): {config.encoder_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(encoder_path.resolve() if local_only else config.encoder_name),
                local_files_only=local_only,
            )
            self.model = HydraModel(
                encoder_name=str(encoder_path.resolve() if local_only else config.encoder_name),
                category_entities=CATEGORY_ENTITIES,
                hidden_size=None,  # use encoder's size so no mismatch
                max_span_width=config.max_span_width,
                dropout=config.dropout,
            )
            self.config.ensure_hidden_size_match(self.model.get_encoder_hidden_size())

        if use_streaming:
            stream_dataset = HydraIterableDataset(
                path=train_path,
                tokenizer=self.tokenizer,
                category_entities=CATEGORY_ENTITIES,
                max_length=config.max_length,
                max_span_width=config.max_span_width,
                text_column=text_column,
                spans_column=spans_column,
                shuffle_buffer_size=getattr(config, "stream_shuffle_buffer", 10000),
                heads_to_train=list(self.heads_to_train),
            )
            num_w = max(0, getattr(config, "num_workers", 0))
            if sys.platform == "win32":
                num_w = min(num_w, 2)  # hybrid: cap at 2 on Windows for stability
            self.loader = DataLoader(
                stream_dataset,
                batch_size=config.batch_size,
                collate_fn=collate_hydra,
                num_workers=num_w,
                pin_memory=torch.cuda.is_available(),  # faster CPU->GPU transfer when training on GPU
            )
            self.val_loader = None
            self._n_val = 0
            self._streaming = True
            if self.verbose:
                print(f"[Hydra] Streaming from file (no full load); num_workers={num_w}")
        else:
            self._streaming = False
            samples = load_data(
                train_path,
                text_column=text_column,
                spans_column=spans_column,
                max_samples=max_samples,
            )
            if not samples:
                raise ValueError(f"No samples loaded from {train_path}")
            if max_samples and self.verbose:
                print(f"[Hydra] Loaded {len(samples)} samples (capped at max_samples={max_samples})")
            full_dataset = HydraDataset(
                samples=samples,
                tokenizer=self.tokenizer,
                category_entities=CATEGORY_ENTITIES,
                max_length=config.max_length,
                max_span_width=config.max_span_width,
                heads_to_train=list(self.heads_to_train),
            )
            val_ratio = getattr(config, "val_ratio", 0.0) or 0.0
            if val_ratio > 0 and len(full_dataset) >= 2:
                n = len(full_dataset)
                n_val = max(1, int(n * val_ratio))
                n_train = n - n_val
                gen = torch.Generator().manual_seed(_SPLIT_SEED)
                train_dataset, val_dataset = random_split(full_dataset, [n_train, n_val], generator=gen)
                self._n_val = n_val
                num_w = max(0, getattr(config, "num_workers", 0))
                if sys.platform == "win32":
                    num_w = min(num_w, 2)  # hybrid: allow up to 2 workers on Windows when config sets it
                pin = torch.cuda.is_available()
                self.loader = DataLoader(
                    train_dataset,
                    batch_size=config.batch_size,
                    shuffle=True,
                    collate_fn=collate_hydra,
                    num_workers=num_w,
                    pin_memory=pin,
                )
                self.val_loader = DataLoader(
                    val_dataset,
                    batch_size=config.batch_size,
                    shuffle=False,
                    collate_fn=collate_hydra,
                    num_workers=num_w,
                    pin_memory=pin,
                )
            else:
                self._n_val = 0
                num_w = max(0, getattr(config, "num_workers", 0))
                if sys.platform == "win32":
                    num_w = min(num_w, 2)  # hybrid: allow up to 2 workers on Windows when config sets it
                self.loader = DataLoader(
                    full_dataset,
                    batch_size=config.batch_size,
                    shuffle=True,
                    collate_fn=collate_hydra,
                    num_workers=num_w,
                    pin_memory=torch.cuda.is_available(),
                )
                self.val_loader = None

        # Selective trainable parameters: only encoder (if train_encoder) and selected heads
        self.model.get_trainable_parameters(
            train_encoder=self.train_encoder, heads_to_train=self.heads_to_train
        )
        encoder_params = [p for n, p in self.model.named_parameters() if p.requires_grad and n.startswith("encoder.")]
        head_params = [p for n, p in self.model.named_parameters() if p.requires_grad and "heads." in n]
        n_enc = sum(p.numel() for p in encoder_params)
        n_heads = sum(p.numel() for p in head_params)
        self.use_amp = getattr(config, "use_amp", False)
        if self.verbose:
            print(f"[Hydra] Encoder: {'TRAINED' if self.train_encoder else 'FROZEN'} ({n_enc} params) | Heads: {sorted(self.heads_to_train)} ({n_heads} params) | Total trainable: {n_enc + n_heads}")

        head_lr = getattr(config, "head_learning_rate", None)
        if head_lr is not None and encoder_params and head_params:
            param_groups = [
                {"params": encoder_params, "lr": config.learning_rate},
                {"params": head_params, "lr": head_lr},
            ]
            if self.verbose:
                print(f"[Hydra] Differential LR: encoder={config.learning_rate}, heads={head_lr}")
            self.optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
        else:
            trainable_params = encoder_params + head_params
            self.optimizer = torch.optim.AdamW(
                trainable_params,
                lr=config.learning_rate,
                weight_decay=0.01,
            )
        self.warmup_ratio = getattr(config, "warmup_ratio", 0.1)
        self.lr_scheduler_type = getattr(config, "lr_scheduler", "linear").lower()
        self.progress_callback = progress_callback
        self.use_amp = getattr(config, "use_amp", False)
        self.entity_class_weight = getattr(config, "entity_class_weight", 1.0)
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp and torch.cuda.is_available() else None

    def _get_model_for_save(self) -> nn.Module:
        """Return the underlying model (strip DataParallel wrapper for saving/loading)."""
        return self.model.module if hasattr(self.model, "module") else self.model

    def train(self, device: Optional[torch.device] = None) -> Dict[str, float]:
        if device is None:
            if torch.cuda.is_available():
                device = torch.device("cuda", 0)
            elif dml_available:
                device = dml_device
            else:
                device = torch.device("cpu")
        if self.verbose:
            if device.type == "cuda":
                gpu_name = torch.cuda.get_device_name(0) if torch.cuda.device_count() else "NVIDIA GPU"
                print(f"[Hydra] Hybrid: CPU (data) + NVIDIA GPU ({gpu_name}) for training")
            elif device.type == "privateuseone":  # DirectML device type
                print(f"[Hydra] Training device: AMD GPU (DirectML)")
            else:
                print(f"[Hydra] Training device: CPU")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        self.model.to(device)
        # Use all available GPUs: combine them via DataParallel (batch split across GPUs)
        n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
        if n_gpus > 1:
            if not isinstance(self.model, nn.DataParallel):
                device_ids = list(range(n_gpus))  # all GPUs: cuda:0, cuda:1, ...
                self.model = nn.DataParallel(self.model, device_ids=device_ids)
            if self.verbose:
                gpu_list = ", ".join(f"cuda:{i}" for i in range(n_gpus))
                print(f"[Hydra] Using all {n_gpus} GPU(s) ({gpu_list}) — DataParallel, batch split across GPUs")
        self.model.train()
        num_epochs = self.config.num_epochs
        verbose = self.verbose
        entity_w = self.entity_class_weight

        # Reproducibility
        seed = getattr(self.config, "seed", 42)
        torch.manual_seed(seed)
        random.seed(seed)
        try:
            import numpy as np
            np.random.seed(seed)
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # Gradient accumulation: effective batch = batch_size * gradient_accumulation_steps
        accum_steps = max(1, getattr(self.config, "gradient_accumulation_steps", 1))
        if accum_steps > 1 and self.verbose:
            print(f"[Hydra] Gradient accumulation: {accum_steps} steps (effective batch = {self.config.batch_size * accum_steps})")

        # Dynamic LR: scheduler with warmup; step once per batch so LR decay stays in sync even when some batches skip backward
        if getattr(self, "_streaming", False):
            est = getattr(self.config, "stream_estimated_steps", 50000)
            total_steps = num_epochs * max(1, est)
        else:
            num_batches = len(self.loader)
            total_steps = num_epochs * max(1, num_batches)
        warmup_steps = int(self.warmup_ratio * total_steps)
        scheduler = None
        if self.lr_scheduler_type == "plateau":
            # Reduce LR on validation (or train) loss plateau; good for small/noisy datasets
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor=0.5, patience=1
            )
            if self.verbose:
                print("[Hydra] LR scheduler: plateau (step on val/train loss each epoch)")
        elif self.lr_scheduler_type != "none" and total_steps > 0:
            try:
                from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
                if self.lr_scheduler_type == "cosine":
                    scheduler = get_cosine_schedule_with_warmup(
                        self.optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
                    )
                else:
                    scheduler = get_linear_schedule_with_warmup(
                        self.optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
                    )
                if self.verbose and warmup_steps > 0:
                    print(f"[Hydra] LR scheduler: {self.lr_scheduler_type}, warmup steps: {warmup_steps}/{total_steps}")
            except Exception:
                scheduler = None

        if self.progress_callback:
            try:
                self.progress_callback(0, num_epochs, 0.0, {"loss": 0.0, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "log_line": "Starting…"})
            except Exception:
                pass

        def _ce_weighted(logits: torch.Tensor, target: torch.Tensor, num_classes: int) -> torch.Tensor:
            w = torch.ones(num_classes, device=logits.device, dtype=logits.dtype)
            w[0] = 1.0
            if num_classes > 1 and entity_w != 1.0:
                w[1:] = entity_w
            return nn.functional.cross_entropy(logits, target, ignore_index=-1, weight=w)

        def _ce_balanced(logits: torch.Tensor, target: torch.Tensor, num_classes: int) -> torch.Tensor:
            """Per-batch inverse frequency: upweight rare (entity) classes so P/R/F1 can learn.
            Cap max weight to avoid instability (e.g. one batch with 1 entity token)."""
            flat = target.view(-1)
            mask = flat >= 0
            if not mask.any():
                return nn.functional.cross_entropy(logits, target, ignore_index=-1)
            counts = torch.zeros(num_classes, device=logits.device)
            for c in range(num_classes):
                counts[c] = (flat == c).sum().float().clamp(min=1.0)
            w = (mask.sum().float() / (num_classes * counts)).to(logits.dtype)
            w = w / w[0].clamp(min=1e-6)
            max_w = 100.0
            w = torch.clamp(w, max=w[0].item() * max_w)
            return nn.functional.cross_entropy(logits, target, ignore_index=-1, weight=w)

        def _ce_entity_only(logits: torch.Tensor, target: torch.Tensor, num_classes: int) -> torch.Tensor:
            """CE only on entity (non-O) positions so gradient is not dominated by O. Gets P/R/F1 moving."""
            flat_logits = logits.view(-1, num_classes)
            flat_target = target.view(-1)
            entity_mask = flat_target > 0
            if not entity_mask.any():
                return torch.tensor(0.0, device=logits.device)
            return nn.functional.cross_entropy(
                flat_logits[entity_mask], flat_target[entity_mask].long(), reduction="mean"
            )

        # When entity_w > 1 we use entity-only + weighted; when <= 1 we use balanced (if enabled) or weighted
        use_balanced = getattr(self.config, "use_balanced_ce", False)
        use_entity_only_loss = entity_w > 1.0

        save_best_by = getattr(self.config, "save_best_by", "f1").lower()
        early_stop_patience = getattr(self.config, "early_stopping_patience", 0) or 0
        save_best_to_disk = getattr(self.config, "save_best_to_disk", True)
        best_metric: Optional[float] = None
        best_state: Optional[Dict[str, torch.Tensor]] = None  # used only when save_best_to_disk is False
        no_improve_epochs = 0
        min_val = max(0, getattr(self.config, "min_val_samples", 5))
        use_val_for_best = (self.val_loader is not None) and (getattr(self, "_n_val", 0) >= min_val)
        if self.val_loader is not None and not use_val_for_best and self.verbose:
            print(f"[Hydra] Validation set has {getattr(self, '_n_val', 0)} samples (< {min_val}); best model and early stopping use train metrics.")

        all_metrics = []
        for epoch in range(num_epochs):
            total_loss = 0.0
            n_batches = 0
            n_batches_with_loss = 0  # only batches with valid (non-NaN/Inf/0) loss for avg_loss denominator
            correct = 0
            total_labels = 0
            n_entity_targets = 0  # count entity (non-O) labels so we can log
            tp = fp = fn = 0  # global micro (span-level, non-O = positive)
            per_cat: Dict[str, Dict[str, int]] = {}  # cat_id -> {tp, fp, fn} for per-head metrics
            self.optimizer.zero_grad()
            accum_step_count = 0
            for batch in self.loader:
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        batch[k] = v.to(device)

                input_ids = batch["input_ids"]
                attention_mask = batch["attention_mask"]
                span_starts = batch["span_starts"]
                span_ends = batch["span_ends"]

                if self.scaler:
                    with torch.amp.autocast("cuda"):
                        logits_per_head = self.model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            active_heads=self.heads_to_train,
                            span_starts=span_starts,
                            span_ends=span_ends,
                        )
                        loss = torch.tensor(0.0, device=device)
                        for cat_id, logits in logits_per_head.items():
                            target_key = f"target_{cat_id}"
                            if target_key not in batch:
                                continue
                            target = batch[target_key]
                            B, N, C = logits.shape
                            flat_target = target.view(-1)
                            if use_entity_only_loss:
                                loss = loss + _ce_entity_only(logits, target, C)
                                loss = loss + 0.1 * _ce_weighted(logits.view(-1, C), flat_target, C)  # keep O signal
                            else:
                                loss = loss + (_ce_balanced if use_balanced else _ce_weighted)(logits.view(-1, C), flat_target, C)
                    if not (torch.isnan(loss).any() or torch.isinf(loss).any() or loss.item() == 0.0):
                        self.scaler.scale(loss / accum_steps).backward()
                        accum_step_count += 1
                        if accum_step_count % accum_steps == 0:
                            self.scaler.unscale_(self.optimizer)
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                            self.optimizer.zero_grad()
                    if scheduler is not None and self.lr_scheduler_type != "plateau":
                        scheduler.step()
                else:
                    logits_per_head = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        active_heads=self.heads_to_train,
                        span_starts=span_starts,
                        span_ends=span_ends,
                    )
                    loss = torch.tensor(0.0, device=device)
                    for cat_id, logits in logits_per_head.items():
                        target_key = f"target_{cat_id}"
                        if target_key not in batch:
                            continue
                        target = batch[target_key]
                        B, N, C = logits.shape
                        flat_target = target.view(-1)
                        if use_entity_only_loss:
                            loss = loss + _ce_entity_only(logits, target, C)
                            loss = loss + 0.1 * _ce_weighted(logits.view(-1, C), flat_target, C)  # keep O signal
                        else:
                            loss = loss + (_ce_balanced if use_balanced else _ce_weighted)(logits.view(-1, C), flat_target, C)
                    if not (torch.isnan(loss).any() or torch.isinf(loss).any() or loss.item() == 0.0):
                        (loss / accum_steps).backward()
                        accum_step_count += 1
                        if accum_step_count % accum_steps == 0:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                    if scheduler is not None and self.lr_scheduler_type != "plateau":
                        scheduler.step()

                pred = None
                flat_target = None
                for cat_id, logits in logits_per_head.items():
                    target_key = f"target_{cat_id}"
                    if target_key not in batch:
                        continue
                    target = batch[target_key]
                    B, N, C = logits.shape
                    flat_target = target.view(-1)
                    pred = logits.view(-1, C).argmax(dim=-1)
                    mask = flat_target >= 0
                    if mask.any():
                        correct += ((pred == flat_target) & mask).sum().item()
                        total_labels += mask.sum().item()
                        target_pos = (flat_target != 0) & mask
                        n_entity_targets += target_pos.sum().item()
                        pred_pos = (pred != 0) & mask
                        # Type-only errors (pred entity, wrong class) count as both FP and FN in micro-avg
                        c_tp = ((pred == flat_target) & target_pos).sum().item()
                        c_fp = (pred_pos & (pred != flat_target)).sum().item()
                        c_fn = (target_pos & (pred != flat_target)).sum().item()
                        tp += c_tp
                        fp += c_fp
                        fn += c_fn
                        if cat_id not in per_cat:
                            per_cat[cat_id] = {"tp": 0, "fp": 0, "fn": 0}
                        per_cat[cat_id]["tp"] += c_tp
                        per_cat[cat_id]["fp"] += c_fp
                        per_cat[cat_id]["fn"] += c_fn
                loss_valid = not (torch.isnan(loss).any() or torch.isinf(loss).any() or loss.item() == 0.0)
                total_loss += (0.0 if not loss_valid else loss.item())
                n_batches += 1
                if loss_valid:
                    n_batches_with_loss += 1

            # Flush remaining accumulated gradients (no extra scheduler step; we already step once per batch)
            if accum_step_count % accum_steps != 0:
                if self.scaler:
                    self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                if self.scaler:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad()

            avg_loss = total_loss / max(n_batches_with_loss, 1)
            accuracy = (correct / total_labels) if total_labels else 0.0
            precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
            # Per-category P/R/F1 so individual head performance is visible (not hidden by global micro-avg)
            per_cat_metrics: Dict[str, Dict[str, float]] = {}
            for cid, c in per_cat.items():
                c_tp, c_fp, c_fn = c["tp"], c["fp"], c["fn"]
                p_c = (c_tp / (c_tp + c_fp)) if (c_tp + c_fp) > 0 else 0.0
                r_c = (c_tp / (c_tp + c_fn)) if (c_tp + c_fn) > 0 else 0.0
                f1_c = (2 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
                per_cat_metrics[cid] = {"precision": p_c, "recall": r_c, "f1": f1_c}
            val_loss, val_acc, val_precision, val_recall, val_f1 = None, None, None, None, None
            val_per_cat: Optional[Dict[str, Dict[str, float]]] = None
            if self.val_loader is not None:
                self.model.eval()
                v_loss = 0.0
                v_n = 0
                v_correct = 0
                v_total = 0
                v_tp = v_fp = v_fn = 0
                v_per_cat: Dict[str, Dict[str, int]] = {}
                with torch.no_grad():
                    for v_batch in self.val_loader:
                        for k, v in v_batch.items():
                            if isinstance(v, torch.Tensor):
                                v_batch[k] = v.to(device)
                        if self.scaler:
                            with torch.amp.autocast("cuda"):
                                v_logits = self.model(
                                    input_ids=v_batch["input_ids"],
                                    attention_mask=v_batch["attention_mask"],
                                    active_heads=self.heads_to_train,
                                    span_starts=v_batch["span_starts"],
                                    span_ends=v_batch["span_ends"],
                                )
                        else:
                            v_logits = self.model(
                                input_ids=v_batch["input_ids"],
                                attention_mask=v_batch["attention_mask"],
                                active_heads=self.heads_to_train,
                                span_starts=v_batch["span_starts"],
                                span_ends=v_batch["span_ends"],
                            )
                        v_batch_loss = torch.tensor(0.0, device=device)
                        for cat_id, logits in v_logits.items():
                            target_key = f"target_{cat_id}"
                            if target_key not in v_batch:
                                continue
                            target = v_batch[target_key]
                            B, N, C = logits.shape
                            flat_target = target.view(-1)
                            if use_entity_only_loss:
                                v_batch_loss = v_batch_loss + _ce_entity_only(logits, target, C)
                                v_batch_loss = v_batch_loss + 0.1 * _ce_weighted(logits.view(-1, C), flat_target, C)
                            else:
                                v_batch_loss = v_batch_loss + (_ce_balanced if use_balanced else _ce_weighted)(logits.view(-1, C), flat_target, C)
                        v_loss += v_batch_loss.item()
                        v_n += 1
                        for cat_id, logits in v_logits.items():
                            target_key = f"target_{cat_id}"
                            if target_key not in v_batch:
                                continue
                            target = v_batch[target_key]
                            B, N, C = logits.shape
                            flat_target = target.view(-1)
                            pred = logits.view(-1, C).argmax(dim=-1)
                            mask = flat_target >= 0
                            if mask.any():
                                target_pos = (flat_target != 0) & mask
                                pred_pos = (pred != 0) & mask
                                c_tp = ((pred == flat_target) & target_pos).sum().item()
                                c_fp = (pred_pos & (pred != flat_target)).sum().item()
                                c_fn = (target_pos & (pred != flat_target)).sum().item()
                                v_correct += ((pred == flat_target) & mask).sum().item()
                                v_total += mask.sum().item()
                                v_tp += c_tp
                                v_fp += c_fp
                                v_fn += c_fn
                                if cat_id not in v_per_cat:
                                    v_per_cat[cat_id] = {"tp": 0, "fp": 0, "fn": 0}
                                v_per_cat[cat_id]["tp"] += c_tp
                                v_per_cat[cat_id]["fp"] += c_fp
                                v_per_cat[cat_id]["fn"] += c_fn
                self.model.train()
                val_loss = v_loss / max(v_n, 1)
                val_acc = (v_correct / v_total) if v_total else 0.0
                val_precision = (v_tp / (v_tp + v_fp)) if (v_tp + v_fp) > 0 else 0.0
                val_recall = (v_tp / (v_tp + v_fn)) if (v_tp + v_fn) > 0 else 0.0
                val_f1 = (2 * val_precision * val_recall / (val_precision + val_recall)) if (val_precision + val_recall) > 0 else 0.0
                val_per_cat = {}
                for cid, c in v_per_cat.items():
                    c_tp, c_fp, c_fn = c["tp"], c["fp"], c["fn"]
                    p_c = (c_tp / (c_tp + c_fp)) if (c_tp + c_fp) > 0 else 0.0
                    r_c = (c_tp / (c_tp + c_fn)) if (c_tp + c_fn) > 0 else 0.0
                    f1_c = (2 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
                    val_per_cat[cid] = {"precision": p_c, "recall": r_c, "f1": f1_c}
            if scheduler is not None and self.lr_scheduler_type == "plateau":
                scheduler.step(val_loss if val_loss is not None else avg_loss)
            ent_info = f" entities:{n_entity_targets}" if self.verbose else ""
            log_line = f"Epoch {epoch + 1}/{num_epochs} loss: {avg_loss:.4f} acc: {accuracy:.4f} P: {precision:.4f} R: {recall:.4f} F1: {f1:.4f}{ent_info}"
            if val_f1 is not None:
                log_line += f" | val loss: {val_loss:.4f} val F1: {val_f1:.4f}"
            metrics = {
                "loss": avg_loss,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "per_category": per_cat_metrics,
                "log_line": log_line,
            }
            if val_loss is not None:
                metrics["val_loss"] = val_loss
                metrics["val_accuracy"] = val_acc
                metrics["val_precision"] = val_precision
                metrics["val_recall"] = val_recall
                metrics["val_f1"] = val_f1
                if val_per_cat is not None:
                    metrics["val_per_category"] = val_per_cat
            all_metrics.append(metrics)
            if self.verbose:
                print(log_line)
            if self.progress_callback:
                try:
                    self.progress_callback(epoch + 1, num_epochs, avg_loss, metrics)
                except Exception:
                    pass

            # Best checkpoint and early stopping: use validation metrics when available
            if use_val_for_best and val_f1 is not None:
                if save_best_by == "loss":
                    current = -val_loss
                else:
                    current = val_f1
            else:
                if save_best_by == "loss":
                    current = -avg_loss
                else:
                    current = f1
            if best_metric is None or current > best_metric:
                best_metric = current
                no_improve_epochs = 0
                if save_best_to_disk:
                    model_to_save = self._get_model_for_save()
                    torch.save(model_to_save.state_dict(), self.output_dir / "best.pt")
                else:
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                if self.verbose and early_stop_patience > 0:
                    print(f"  [best so far: {save_best_by}={current:.4f}]")
            else:
                no_improve_epochs += 1
            if early_stop_patience > 0 and no_improve_epochs >= early_stop_patience:
                if self.verbose:
                    print(f"  Early stopping (no improvement for {early_stop_patience} epochs).")
                break

        # Restore best checkpoint and save
        best_pt = self.output_dir / "best.pt"
        if save_best_to_disk and best_pt.exists():
            state = torch.load(best_pt, map_location="cpu", weights_only=True)
            self._get_model_for_save().load_state_dict(state, strict=True)
            try:
                best_pt.unlink()
            except Exception:
                pass
        elif best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.to(device)
        self._save(device)
        # Write metrics for production monitoring / debugging (include validation when used)
        try:
            payload = {"epoch_metrics": all_metrics, "best_metric": best_metric}
            val_f1_list = [m.get("val_f1") for m in all_metrics if m.get("val_f1") is not None]
            val_loss_list = [m.get("val_loss") for m in all_metrics if m.get("val_loss") is not None]
            if val_f1_list or val_loss_list:
                payload["validation_used"] = True
                if val_f1_list:
                    payload["best_val_f1"] = max(val_f1_list)
                    payload["val_f1_per_epoch"] = val_f1_list
                if val_loss_list:
                    payload["best_val_loss"] = min(val_loss_list)
                    payload["val_loss_per_epoch"] = val_loss_list
            else:
                payload["validation_used"] = False
            with open(self.output_dir / "training_metrics.json", "w") as f:
                json.dump(payload, f, indent=2)
        except Exception:
            pass
        if not all_metrics:
            return {"loss": 0.0, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "epoch_metrics": []}
        last = all_metrics[-1]
        return {
            "loss": last["loss"],
            "accuracy": last["accuracy"],
            "precision": last["precision"],
            "recall": last["recall"],
            "f1": last["f1"],
            "epoch_metrics": all_metrics,
        }

    def _save(self, device: torch.device) -> None:
        # Extract state from GPU without moving whole model (avoids DataParallel desync / move-to-CPU issues)
        model_to_save = self._get_model_for_save()
        state_cpu = {k: v.cpu().clone() for k, v in model_to_save.state_dict().items()}
        # Keep .pt (PyTorch state_dict) so the model stays trainable for further training.
        # Do not replace with inference-only formats (e.g. ONNX, .bin, .pkl) if you need to continue training.
        torch.save({
            "model_state": state_cpu,
            "config": {
                "encoder_name": self.config.encoder_name,
                "hidden_size": self.config.hidden_size,
                "max_length": self.config.max_length,
                "max_span_width": self.config.max_span_width,
                "dropout": self.config.dropout,
                "category_entities": CATEGORY_ENTITIES,
            },
        }, self.output_dir / "hydra.pt")
        self.tokenizer.save_pretrained(self.output_dir)
        with open(self.output_dir / "train_config.json", "w") as f:
            json.dump({
                "heads_trained": list(self.heads_to_train),
                "train_encoder": self.train_encoder,
            }, f, indent=2)
        # Model was never moved off device

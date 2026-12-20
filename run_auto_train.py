"""
Full training pipeline: Phase 1 (Hydra on 11 langs) → Phase 2 (5 heads, encoder frozen) → Phase 3 (XGBoost).

Usage:
  python run_auto_train.py              # Phase 1 + 2 + 3 (full data)
  python run_auto_train.py --no-xgboost # Skip Phase 3
  python run_auto_train.py --xgboost-fast  # Phase 3 with smaller samples (faster)

Encoder: MuRIL Large (1024-d). Offline: python scripts/download_default_model.py
Clean slate: python scripts/clean_for_fresh_training.py
"""

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

try:
    import torch_directml
    dml_available = True
except ImportError:
    dml_available = False

from config import CATEGORY_IDS
from config.model_config import HydraModelConfig
from config.dataset_paths import DATASETS_BALANCED, KEEP_DROP_DATASET_DIR, get_all_phase2_train_paths
from training.trainer import HydraTrainer

# --- Paths ---
DATASETS_NAAMAPADAM = ROOT / "datasets" / "naamapadam" / "data"
SAVED_MODELS = ROOT / "saved_models"
BACKUP_DIR = SAVED_MODELS / "backup"
DOWNLOADED_MODELS = ROOT / "downloaded_models"
PHASE1_OUTPUT = SAVED_MODELS / "hydra_naamapadam"
XGBOOST_OUT_DIR = SAVED_MODELS / "xgboost"

# Encoder: prefer local path for offline. Set OFFLINE_ENCODER_PATH or LOCAL_OFFLINE_ENCODER in code.
LOCAL_OFFLINE_ENCODER: Optional[str] = os.environ.get("OFFLINE_ENCODER_PATH") or None
DEFAULT_ENCODER_HF_ID = "google/muril-large-cased"
DEFAULT_ENCODER_LOCAL_DIR = DOWNLOADED_MODELS / "muril-large-cased"

# Phase 2 head paths (from config)
PHASE2_HEADS_AND_PATHS = get_all_phase2_train_paths()

# Phase 3 sample caps when using --xgboost-fast (None = no cap, full data)
XGBOOST_GATE_MAX_SAMPLES = 50_000
XGBOOST_PARALLEL_MAX_SAMPLES = 25_000
XGBOOST_KEEP_DROP_MAX_SAMPLES = 50_000

# Batch size by GPU memory (GB). (min_gb, per_gpu_batch); default 16 for CPU or on error.
_GPU_BATCH_BY_MEMORY = [(40, 48), (24, 32), (16, 24), (12, 20), (8, 16)]


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _naamapadam_train_path(lang: str) -> Path:
    return DATASETS_NAAMAPADAM / f"{lang}_train.json"


def _run_subprocess(cmd: list, step_name: str) -> None:
    """Run a subprocess; raise RuntimeError on non-zero exit."""
    result = subprocess.run(cmd, cwd=str(ROOT))
    if result.returncode != 0:
        raise RuntimeError(f"{step_name} failed (exit {result.returncode})")


def _run_phase1(config: HydraModelConfig, device: torch.device) -> Path:
    """Train all 7 heads on each of the 11 Naamapadam languages using existing JSON files only (no conversion)."""
    _scripts = ROOT / "scripts"
    if str(_scripts) not in sys.path:
        sys.path.insert(0, str(_scripts))
    from naamapadam_convert import NAAMAPADAM_LANGS

    if not DATASETS_NAAMAPADAM.exists():
        raise FileNotFoundError(
            f"Naamapadam data dir not found: {DATASETS_NAAMAPADAM}. "
            "Ensure datasets/naamapadam/data exists with as_train.json, bn_train.json, ... (11 lang files)."
        )
    output_dir = PHASE1_OUTPUT
    _ensure_dir(output_dir)
    config.use_streaming = False  # per-lang JSON loaded in memory

    current = None  # pretrained_model_dir: None for first lang, then output_dir
    for lang in NAAMAPADAM_LANGS:
        train_path = _naamapadam_train_path(lang)
        if not train_path.exists():
            print(f"[run_auto_train] Phase 1: skip {lang} (file not found: {train_path})")
            continue
        print(f"[run_auto_train] Phase 1: lang {lang} -> use existing {train_path.name}, train all 7 heads, 5 epochs (pretrained={current or 'scratch'})")
        trainer = HydraTrainer(
            config=config,
            train_path=str(train_path),
            output_dir=str(output_dir),
            heads_to_train=list(CATEGORY_IDS),
            train_encoder=True,
            pretrained_model_dir=str(current) if current else None,
        )
        try:
            trainer.train(device=device)
        except RuntimeError as e:
            msg = str(e).lower()
            if "not enough gpu" in msg or "not enough memory" in msg or "could not allocate" in msg:
                # Try reducing batch size on GPU a couple times before falling back to CPU
                print("[run_auto_train] GPU out-of-memory detected. Will try smaller batches on GPU, then CPU if needed.")
                success = False
                for attempt in (1, 2):
                    old_bs = getattr(config, "batch_size", None)
                    config.batch_size = max(1, int((old_bs or 1) // 2))
                    print(f"[run_auto_train] Retry {attempt}: reducing batch_size to {config.batch_size} and retrying on GPU...")
                    # recreate trainer so DataLoader/batching uses new config
                    trainer = HydraTrainer(
                        config=config,
                        train_path=str(train_path),
                        output_dir=str(output_dir),
                        heads_to_train=list(CATEGORY_IDS),
                        train_encoder=True,
                        pretrained_model_dir=str(current) if current else None,
                    )
                    try:
                        trainer.train(device=device)
                        success = True
                        break
                    except RuntimeError as e2:
                        print(f"[run_auto_train] Retry {attempt} failed: {e2}")
                        continue
                if not success:
                    print("[run_auto_train] All GPU retries failed. Retrying this language on CPU (slower)...")
                    trainer = HydraTrainer(
                        config=config,
                        train_path=str(train_path),
                        output_dir=str(output_dir),
                        heads_to_train=list(CATEGORY_IDS),
                        train_encoder=True,
                        pretrained_model_dir=str(current) if current else None,
                    )
                    trainer.train(device=torch.device("cpu"))
            else:
                raise
        if not (output_dir / "hydra.pt").exists():
            raise RuntimeError(f"Phase 1 lang '{lang}' did not save model: {output_dir / 'hydra.pt'}")
        current = output_dir
    if current is None:
        raise FileNotFoundError("No Naamapadam language had data. Check datasets/naamapadam/data/ for as_train.json, hi_train.json, etc.")
    print(f"[run_auto_train] Phase 1 done (trained on 11 langs using existing JSON only). Model at {output_dir}")
    return output_dir


def _run_phase2(config: HydraModelConfig, pretrained_dir: Path, device: torch.device) -> Path:
    """Train each of the 5 heads (pii, pci, phi, finance, secrets) one-by-one on balanced files; encoder frozen."""
    if not (pretrained_dir / "hydra.pt").exists():
        raise FileNotFoundError(f"Pretrained model not found: {pretrained_dir / 'hydra.pt'}")

    if not DATASETS_BALANCED.exists():
        raise FileNotFoundError(f"Balanced dataset dir not found: {DATASETS_BALANCED}")

    current = pretrained_dir
    for head_id, train_file in PHASE2_HEADS_AND_PATHS:
        if not train_file.exists():
            raise FileNotFoundError(f"Balanced file not found: {train_file}")

        output_dir = SAVED_MODELS / f"hydra_after_{head_id}"
        _ensure_dir(output_dir)
        print(f"[run_auto_train] Phase 2: head '{head_id}' only on {train_file.name} (encoder frozen) -> {output_dir}")
        trainer = HydraTrainer(
            config=config,
            train_path=str(train_file.resolve()),
            output_dir=str(output_dir),
            heads_to_train=[head_id],
            train_encoder=False,  # Phase 2: freeze encoder; only the 5 heads are trained on balanced data
            pretrained_model_dir=str(current),
        )
        trainer.train(device=device)
        if not (output_dir / "hydra.pt").exists():
            raise RuntimeError(f"Phase 2 step '{head_id}' did not save model: {output_dir / 'hydra.pt'}")
        print(f"[run_auto_train] Phase 2 step '{head_id}' done.")
        current = output_dir

    return current


def _backup_final(final_dir: Path) -> Path:
    """Copy final model dir to saved_models/backup/hydra_final_<timestamp>."""
    _ensure_dir(BACKUP_DIR)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"hydra_final_{ts}"
    if final_dir.resolve() == backup_path.resolve():
        return final_dir
    print(f"[run_auto_train] Backing up final model to {backup_path}")
    shutil.copytree(final_dir, backup_path, dirs_exist_ok=False)
    if not (backup_path / "hydra.pt").exists():
        raise RuntimeError(f"Backup missing hydra.pt: {backup_path}")
    print(f"[run_auto_train] Backup saved at {backup_path}")
    return backup_path


def _run_phase3_xgboost(
    final_hydra_dir: Path,
    max_gate: Optional[int],
    max_parallel: Optional[int],
    max_keep_drop: Optional[int],
) -> None:
    """Train XGBoost models: gate, 5 parallel, then generate keep_drop dataset and train from CSV for best accuracy."""
    _ensure_dir(XGBOOST_OUT_DIR)
    out_dir = str(XGBOOST_OUT_DIR)
    hydra_dir = str(final_hydra_dir.resolve())
    keep_drop_data_dir = str(KEEP_DROP_DATASET_DIR)

    # 1. Gate (doc-level)
    cmd_gate = [sys.executable, "-m", "approach3.train_gate", "--out-dir", out_dir]
    if max_gate is not None:
        cmd_gate.extend(["--max-samples", str(max_gate)])
    print(f"[run_auto_train] Phase 3 (XGBoost): training gate (max_samples={max_gate})...")
    r = subprocess.run(cmd_gate, cwd=str(ROOT))
    if r.returncode != 0:
        raise RuntimeError(f"XGBoost gate training failed (exit {r.returncode})")

    # 2. Parallel (per head)
    cmd_parallel = [sys.executable, "-m", "approach3.train_parallel", "--out-dir", out_dir]
    if max_parallel is not None:
        cmd_parallel.extend(["--max-samples", str(max_parallel)])
    print(f"[run_auto_train] Phase 3 (XGBoost): training 5 parallel models (max_samples={max_parallel})...")
    r = subprocess.run(cmd_parallel, cwd=str(ROOT))
    if r.returncode != 0:
        raise RuntimeError(f"XGBoost parallel training failed (exit {r.returncode})")

    # 3. Generate keep_drop dataset (proper CSV per head, balanced for best accuracy)
    _ensure_dir(KEEP_DROP_DATASET_DIR)
    cmd_gen = [
        sys.executable, str(ROOT / "scripts" / "generate_keep_drop_dataset.py"),
        "--hydra-dir", hydra_dir,
        "--out-dir", keep_drop_data_dir,
        "--balance",
        "--threshold", "0.25",
    ]
    if max_keep_drop is not None:
        cmd_gen.extend(["--max-samples", str(max_keep_drop)])
    print(f"[run_auto_train] Phase 3 (XGBoost): generating keep_drop dataset (max_samples={max_keep_drop}, balance=True)...")
    r = subprocess.run(cmd_gen, cwd=str(ROOT))
    if r.returncode != 0:
        raise RuntimeError(f"Keep/drop dataset generation failed (exit {r.returncode})")

    # 4. Train keep_drop from generated CSV (tuned for high accuracy)
    cmd_keep_drop = [
        sys.executable, "-m", "approach3.train_keep_drop",
        "--data-dir", keep_drop_data_dir,
        "--out-dir", out_dir,
        "--early-stopping", "40",
    ]
    print(f"[run_auto_train] Phase 3 (XGBoost): training 5 keep_drop models from generated dataset...")
    r = subprocess.run(cmd_keep_drop, cwd=str(ROOT))
    if r.returncode != 0:
        raise RuntimeError(f"XGBoost keep_drop training failed (exit {r.returncode})")

    print(f"[run_auto_train] Phase 3 (XGBoost) done. Models in {XGBOOST_OUT_DIR}")


def _gpu_max_batch_size() -> int:
    """Pick per-GPU batch size (AMP + MuRIL Large + 7 heads, max_length 192). With multiple GPUs we use this * n_gpus so all GPUs are used."""
    if torch.cuda.is_available():
        try:
            # Use first device for memory estimate; DataParallel splits batch across all GPUs
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if total_gb >= 40:
                per_gpu = 48
            elif total_gb >= 24:
                per_gpu = 32
            elif total_gb >= 16:
                per_gpu = 24
            elif total_gb >= 12:
                per_gpu = 20
            elif total_gb >= 8:
                per_gpu = 16
            else:
                per_gpu = 16
            n_gpus = torch.cuda.device_count()
            # Total batch = per_gpu * n_gpus so each GPU gets per_gpu samples (all GPUs utilized)
            return per_gpu * max(1, n_gpus)
        except Exception:
            pass
    elif dml_available:
        # AMD GPUs exposed via DirectML on Windows often have limited memory (e.g. 4GB mobile GPUs).
        # Use a conservative per-device batch size to avoid OOMs. If this still OOMs we fall back to CPU below.
        return 4
    return 16


def _enable_max_gpu() -> None:
    """Set options to maximize GPU utilization when CUDA is available."""
    if not torch.cuda.is_available():
        return
    # Faster convolutions when input sizes are stable (typical for fixed max_length)
    if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "benchmark"):
        torch.backends.cudnn.benchmark = True
    # Allow PyTorch to use full GPU memory (no conservative allocation)
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


def _fast_config(config: HydraModelConfig) -> None:
    """Optimized training: hybrid (CPU data load + NVIDIA GPU), AMP, max batch, 5 epochs, validation for best model."""
    config.use_amp = torch.cuda.is_available()  # AMP only when NVIDIA GPU available
    if torch.cuda.is_available():
        config.batch_size = _gpu_max_batch_size()
    elif dml_available:
        config.batch_size = 1  # safest for small AMD GPUs
    else:
        config.batch_size = 16
    config.num_epochs = 5
    config.head_learning_rate = 1e-3
    config.val_ratio = 0.1  # 10% validation for best-model selection (better accuracy)
    config.early_stopping_patience = 2  # stop if no improvement for 2 epochs
    if torch.cuda.is_available():
        config.num_workers = 4 if not sys.platform.startswith("win") else 2
    else:
        config.num_workers = 2 if not sys.platform.startswith("win") else 0
    config.max_length = 192
    config.stream_shuffle_buffer = 50_000
    config.mixed_device = False


def main() -> None:
    ap = argparse.ArgumentParser(description="Full Hydra + XGBoost training pipeline (no human input; Phase 3 runs by default)")
    ap.add_argument("--no-xgboost", action="store_true", help="Skip Phase 3 (do not train gate, parallel, keep_drop)")
    ap.add_argument("--xgboost-fast", action="store_true", help="Phase 3 with reduced dataset (faster); default is full dataset")
    args = ap.parse_args()

    # Default: train everything — Phase 1, Phase 2, and Phase 3 (gate + parallel + keep_drop) with full dataset
    do_xgboost = not args.no_xgboost
    xgboost_full = not args.xgboost_fast
    if do_xgboost:
        print("[run_auto_train] Phase 3 (XGBoost): gate + 5 parallel + 5 keep_drop — full dataset (no cap).")
    print("[run_auto_train] Starting full pipeline (Phase 1: 11 langs; Phase 2: 5 heads; " + ("Phase 3: gate + parallel + keep_drop" if do_xgboost else "no Phase 3") + ").")
    config = HydraModelConfig()
    if LOCAL_OFFLINE_ENCODER:
        path = Path(LOCAL_OFFLINE_ENCODER.strip())
        if path.exists():
            config.encoder_name = str(path.resolve())
            print(f"[run_auto_train] Using local offline backbone only: {config.encoder_name} (no download).")
        else:
            print(f"[run_auto_train] WARNING: LOCAL_OFFLINE_ENCODER path not found: {path}. Using config default (may download).")
    else:
        # Use MuRIL Large (Indic); prefer local for offline
        if DEFAULT_ENCODER_LOCAL_DIR.is_dir() and (DEFAULT_ENCODER_LOCAL_DIR / "config.json").exists():
            config.encoder_name = str(DEFAULT_ENCODER_LOCAL_DIR.resolve())
            print(f"[run_auto_train] Using local MuRIL Large: {config.encoder_name}")
        else:
            config.encoder_name = DEFAULT_ENCODER_HF_ID
            print(f"[run_auto_train] Using MuRIL Large (1024-d, Indic). For offline: python scripts/download_default_model.py")
    _fast_config(config)
    # Hybrid training: always use CPU for data loading + GPU for model training when available.
    # Prefer NVIDIA CUDA when available; for DirectML (AMD), use CPU-only (mixed-device has tensor device issues).
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        device = torch.device("cuda", 0)
    elif dml_available:
        import torch_directml
        device = torch_directml.device()
    else:
        device = torch.device("cpu")

    print(f"[run_auto_train] >>> Mode: GPU (CUDA or DirectML) if available; else CPU <<<")
    if device.type == "cuda":
        _enable_max_gpu()
        n_gpus = torch.cuda.device_count()
        gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        gpu_name = torch.cuda.get_device_name(0) if n_gpus else "NVIDIA GPU"
        nw = getattr(config, "num_workers", 0)
        if n_gpus > 1:
            gpu_list = ", ".join(f"cuda:{i}" for i in range(n_gpus))
            print(f"[run_auto_train] Hybrid: CPU (data load, {nw} workers) + NVIDIA GPU ({n_gpus}x {gpu_name}, {gb:.1f} GB) — batch={config.batch_size}, AMP=on.")
        else:
            print(f"[run_auto_train] Hybrid: CPU (data load, {nw} workers) + NVIDIA GPU ({gpu_name}, {gb:.1f} GB) — batch={config.batch_size}, AMP=on.")
    elif dml_available and device is not None and getattr(device, 'type', '') != 'cpu':
        nw = getattr(config, "num_workers", 0)
        print(f"[run_auto_train] DirectML: CPU (data load, {nw} workers) + AMD GPU (DirectML) — batch={config.batch_size}, AMP=off.")
    else:
        print(f"[run_auto_train] CPU only (batch_size={config.batch_size}). To use NVIDIA GPU: pip install torch --index-url https://download.pytorch.org/whl/cu121")
    # Optional: cap samples for a quick run; set to None for full data
    # config.max_samples = 1000
    # Log datasets and heads so you can confirm training on all data with each head properly
    _scripts = ROOT / "scripts"
    if str(_scripts) not in sys.path:
        sys.path.insert(0, str(_scripts))
    try:
        from naamapadam_convert import NAAMAPADAM_LANGS
        phase1_files = [f"{lang}_train.json" for lang in NAAMAPADAM_LANGS]
        print(f"[run_auto_train] Phase 1: all 7 heads on {len(phase1_files)} datasets -> {DATASETS_NAAMAPADAM}/ ({', '.join(phase1_files[:3])} ...)")
        print(f"[run_auto_train] Phase 2: 5 heads one-by-one (encoder frozen) -> {[(h, p.name) for h, p in PHASE2_HEADS_AND_PATHS]}")
    except Exception:
        pass
    try:
        phase1_dir = _run_phase1(config, device)
        final_dir = _run_phase2(config, phase1_dir, device)
        _backup_final(final_dir)
        if do_xgboost:
            # Full dataset by default (no cap); use caps only if --xgboost-fast
            max_gate = None if xgboost_full else XGBOOST_GATE_MAX_SAMPLES
            max_parallel = None if xgboost_full else XGBOOST_PARALLEL_MAX_SAMPLES
            max_keep_drop = None if xgboost_full else XGBOOST_KEEP_DROP_MAX_SAMPLES
            _run_phase3_xgboost(final_dir, max_gate, max_parallel, max_keep_drop)
        print("[run_auto_train] All done. Final model:", final_dir)
    except Exception as e:
        print("[run_auto_train] FAILED:", e, file=sys.stderr)
        raise


if __name__ == "__main__":
    main()

"""
FastAPI backend: upload data, train (with head selection), detect (with head selection), list models.
"""

import os
import sys
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Project root and path (all absolute so saved_models is found regardless of cwd)
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
UPLOAD_DIR = (ROOT / "uploads").resolve()
MODELS_DIR = (ROOT / "saved_models").resolve()
DOWNLOADED_MODELS_DIR = (ROOT / "downloaded_models").resolve()
# Only 2 model slots for resource optimization: latest (newest) and previous (one before).
LATEST_MODEL_NAME = "latest"
PREVIOUS_MODEL_NAME = "previous"
ALLOWED_MODEL_NAMES = (LATEST_MODEL_NAME, PREVIOUS_MODEL_NAME)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DOWNLOADED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
for slot in ALLOWED_MODEL_NAMES:
    (MODELS_DIR / slot).mkdir(parents=True, exist_ok=True)


def _resolve_encoder_to_local_path(encoder_name: str) -> str:
    """Use local downloaded encoder if available so training does not download from HF."""
    if not encoder_name or not encoder_name.strip():
        return encoder_name
    name = encoder_name.strip()
    # Already a local path that exists
    if Path(name).exists():
        return name
    # Check downloaded_models/<short_name>
    short = name.split("/")[-1] if "/" in name else name
    local_path = DOWNLOADED_MODELS_DIR / short
    if local_path.is_dir() and (local_path / "config.json").exists():
        return str(local_path)
    return name

# Training jobs: job_id -> { status, current_epoch, total_epochs, loss_history, metrics, error, model_name }
TRAINING_JOBS: Dict[str, Dict[str, Any]] = {}

app = FastAPI(title="Hydra Sensitive Info Detection", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Pydantic models ---

class TrainRequest(BaseModel):
    train_file_id: str  # under uploads/
    heads_to_train: List[str]
    train_encoder: bool = True
    encoder_name: str = "google/muril-large-cased"  # MuRIL Large (Indic); run scripts/download_default_model.py for offline
    batch_size: int = 8
    max_length: int = 256
    num_epochs: int = 3
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1  # LR warmup fraction of total steps (balanced for small and huge datasets)
    lr_scheduler: str = "linear"  # "linear" | "cosine" | "none"
    output_name: Optional[str] = None
    verbose: bool = True   # terminal epoch logs; False = quiet (UI still gets progress)
    use_amp: bool = False  # mixed precision for faster GPU training
    entity_class_weight: float = 2.0  # weight for entity (non-O) classes; 1.0 = no reweight (helps P/R/F1)
    device: str = "auto"   # "auto" = use GPU if available; "cuda" = force GPU; "cpu" = force CPU (for fast training use auto/cuda)
    num_workers: int = 0   # DataLoader workers (0 = single-threaded; 2–4 for large datasets)
    max_samples: Optional[int] = None  # Cap samples loaded into RAM (JSONL/CSV); None = load all
    use_streaming: bool = False  # If True, stream from file (no full load); no validation split
    gradient_accumulation_steps: int = 1  # Effective batch = batch_size * this (use >1 to avoid OOM)
    save_best_to_disk: bool = True  # Save best checkpoint to disk (reduces peak RAM); False = keep in memory
    val_ratio: float = 0.15  # Validation fraction (0 = no val); e.g. 0.15 = 15% holdout
    min_val_samples: int = 5  # If val set has fewer samples, best/early-stop use train metrics
    delete_upload_after_training: bool = True  # Delete uploaded file after job completes to avoid growing project size
    pretrained_model_name: Optional[str] = None  # Saved model folder name (e.g. hydra_abc123); use as starting point instead of base encoder


class DetectRequest(BaseModel):
    """Provide either 'text' or 'json' (or both; text takes precedence). JSON can be an object with keys like text, content, body, data, input."""
    text: Optional[str] = None
    json: Optional[Any] = None
    model_name: str = "latest"
    active_heads: Optional[List[str]] = None  # None = all
    threshold: float = 0.5
    use_approach3: bool = False  # If True: Hydra + XGBoost parallel, merge, keep/drop (requires trained XGBoost models)
    use_xgboost_gate: bool = False  # When use_approach3 or use_xgboost_only: if True and gate says not sensitive, return []
    use_xgboost_only: bool = False  # If True: run only XGBoost (parallel + keep/drop) for selected heads, no Hydra


class EmbedRequest(BaseModel):
    """Encoder-only embeddings for RAG. Provide 'text', 'texts', or 'json' (or combine). JSON: object with text/content/body or array of such objects."""
    text: Optional[str] = None
    texts: Optional[List[str]] = None
    json: Optional[Any] = None
    model_name: str = "latest"
    pooling: str = "mean"  # "mean" | "cls"


class EntityResult(BaseModel):
    category: str
    label: str
    start: int
    end: int
    span: str
    score: float


# --- Extract text from JSON input (for detect/embed) ---
_TEXT_KEYS = ("text", "content", "body", "data", "input", "message", "source_text", "document")


def _text_from_json(obj: Any) -> Optional[str]:
    """Extract a single text string from a JSON object. Tries common keys; supports nested dict or list of one."""
    if obj is None:
        return None
    if isinstance(obj, str) and obj.strip():
        return obj.strip()
    if isinstance(obj, dict):
        for k in _TEXT_KEYS:
            if k in obj and obj[k] is not None:
                v = obj[k]
                if isinstance(v, str) and v.strip():
                    return v.strip()
                if isinstance(v, (dict, list)):
                    out = _text_from_json(v)
                    if out:
                        return out
        for v in obj.values():
            out = _text_from_json(v)
            if out:
                return out
    if isinstance(obj, list) and len(obj) > 0:
        return _text_from_json(obj[0])
    return None


def _texts_from_json(obj: Any) -> List[str]:
    """Extract one or more text strings from JSON (single object -> one text; array of objects -> one text per item)."""
    if obj is None:
        return []
    if isinstance(obj, str) and obj.strip():
        return [obj.strip()]
    if isinstance(obj, list):
        out = []
        for item in obj:
            t = _text_from_json(item)
            if t:
                out.append(t)
        return out
    t = _text_from_json(obj)
    return [t] if t else []


# --- Validation constants (production safety) ---
MAX_DETECT_TEXT_LENGTH = 50_000
MAX_BATCH_SIZE = 64
MIN_BATCH_SIZE = 1
MAX_EPOCHS = 100
MIN_EPOCHS = 1
MAX_TRAIN_MAX_LENGTH = 512
MIN_TRAIN_MAX_LENGTH = 32
MAX_NUM_WORKERS = 16


def _safe_model_name(name: str) -> bool:
    """Allow only alphanumeric, underscore, hyphen (no path traversal)."""
    if not name or not name.strip():
        return False
    s = name.strip()
    return len(s) <= 128 and all(c.isalnum() or c in "_-" for c in s)


def _resolve_device(device: str):
    """Resolve device string to torch.device. 'auto' = cuda if available else cpu. Raises HTTPException if invalid."""
    import torch
    d = (device or "auto").strip().lower()
    if d not in ("auto", "cuda", "cpu"):
        raise HTTPException(400, "device must be 'auto', 'cuda', or 'cpu'.")
    if d == "cuda" and not torch.cuda.is_available():
        raise HTTPException(400, "CUDA (GPU) requested but not available. Use device='auto' or 'cpu'.")
    if d == "cuda":
        return torch.device("cuda")
    if d == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- Routes ---

@app.get("/health")
def health():
    """Health check for load balancers and monitoring."""
    return {"status": "ok", "service": "hydra"}


def _suggested_batch_size(device: str) -> int:
    """Return batch size based on device: CPU = 8, GPU = by VRAM. Used for training (no user input)."""
    device = (device or "cpu").strip().lower()
    if device != "cuda":
        return 8  # CPU: safe default
    try:
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
            return 8
        props = torch.cuda.get_device_properties(0)
        total_mb = (props.total_memory or 0) / (1024 * 1024)
        if total_mb >= 24000:
            return 32
        if total_mb >= 16000:
            return 24
        if total_mb >= 11000:
            return 16
        if total_mb >= 8000:
            return 12
        if total_mb >= 6000:
            return 8
        if total_mb >= 4000:
            return 4
        return 2
    except Exception:
        return 8


@app.get("/device")
def get_device():
    """Return all GPU details for fast training. Batch size is set automatically from this when training."""
    try:
        import torch
        cuda = torch.cuda.is_available()
        gpus: List[Dict[str, Any]] = []
        if cuda:
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                total_mb = (props.total_memory or 0) / (1024 * 1024)
                try:
                    free_mb = (torch.cuda.mem_get_info(i)[0] if hasattr(torch.cuda, "mem_get_info") else 0) / (1024 * 1024)
                except Exception:
                    free_mb = 0
                gpus.append({
                    "index": i,
                    "name": props.name if hasattr(props, "name") else f"GPU {i}",
                    "total_memory_mb": round(total_mb, 0),
                    "free_memory_mb": round(free_mb, 0) if free_mb else None,
                    "major": getattr(props, "major", None),
                    "minor": getattr(props, "minor", None),
                })
        suggested_batch_size = _suggested_batch_size("cuda" if cuda else "cpu")
        return {
            "cuda_available": cuda,
            "device_count": torch.cuda.device_count() if cuda else 0,
            "gpus": gpus,
            "recommendation": "cuda" if cuda else "cpu",
            "device": "cuda" if cuda else "cpu",
            "suggested_batch_size": suggested_batch_size,
        }
    except Exception:
        return {"cuda_available": False, "device_count": 0, "gpus": [], "recommendation": "cpu", "device": "cpu", "suggested_batch_size": 8}


@app.get("/")
def root():
    if os.environ.get("BACKEND_ONLY", "").strip().lower() in ("1", "true", "yes"):
        return {"service": "Hydra", "version": "1.0", "docs": "/docs", "openapi": "/openapi.json"}
    index = ROOT / "dashboard" / "index.html"
    if index.exists():
        return FileResponse(index)
    return {"service": "Hydra", "version": "1.0"}


@app.get("/dashboard")
def dashboard():
    if os.environ.get("BACKEND_ONLY", "").strip().lower() in ("1", "true", "yes"):
        return {"service": "Hydra", "version": "1.0", "docs": "/docs"}
    return FileResponse(ROOT / "dashboard" / "index.html")


@app.get("/categories")
def get_categories():
    from config import CATEGORY_IDS, CATEGORY_NAMES, CATEGORY_ENTITIES
    return {
        "categories": [
            {"id": cid, "name": CATEGORY_NAMES.get(cid, cid), "entities": CATEGORY_ENTITIES.get(cid, [])}
            for cid in CATEGORY_IDS
        ]
    }


# Default encoder: MuRIL Large (best for Indian languages, 1024-d).
DEFAULT_ENCODER_ID = "muril-large-cased"
DEFAULT_ENCODER_HF_ID = "google/muril-large-cased"  # Full HuggingFace id when not local


@app.get("/encoders/available")
def list_encoders():
    """Return only the default encoder. No HuggingFace list — use default or start from a trained model (latest/previous)."""
    local_path = DOWNLOADED_MODELS_DIR / DEFAULT_ENCODER_ID
    if local_path.is_dir() and (local_path / "config.json").exists():
        single = [{"id": str(local_path), "name": f"{DEFAULT_ENCODER_ID} (default)", "source": "local", "default": True}]
    else:
        single = [{"id": DEFAULT_ENCODER_HF_ID, "name": f"{DEFAULT_ENCODER_ID} (default)", "source": "default", "default": True}]
    return {"local": single, "huggingface": [], "default_id": DEFAULT_ENCODER_HF_ID}


def _list_saved_model_dirs(sort_newest_first: bool = False):
    """Return only allowed slots (latest, previous) that have hydra.pt. Latest first."""
    names = []
    for base in (MODELS_DIR, Path.cwd() / "saved_models"):
        base = Path(base).resolve()
        if not base.is_dir():
            continue
        for slot in ALLOWED_MODEL_NAMES:
            p = base / slot
            if p.is_dir() and (p / "hydra.pt").exists() and slot not in names:
                names.append(slot)
        if len(names) == 2:
            break
    return [n for n in (LATEST_MODEL_NAME, PREVIOUS_MODEL_NAME) if n in names]


def _resolve_model_dir(model_name: str) -> Optional[Path]:
    """Resolve model name to full path. Only 'latest' and 'previous' are valid."""
    name = (model_name or "").strip()
    if not name or name not in ALLOWED_MODEL_NAMES:
        return None
    for base in (MODELS_DIR, Path.cwd() / "saved_models"):
        base = Path(base).resolve()
        candidate = base / name
        if candidate.is_dir() and (candidate / "hydra.pt").exists():
            return candidate
    return None


@app.get("/models")
def list_models():
    """List model slots: 'latest' and/or 'previous' (only these two are used for resource optimization)."""
    names = _list_saved_model_dirs(sort_newest_first=True)
    return {"models": names, "path": str(MODELS_DIR), "slots": list(ALLOWED_MODEL_NAMES)}


@app.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
):
    """Upload CSV or JSON for training. Returns file_id for use in /train."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".csv", ".json"):
        raise HTTPException(400, "Only .csv or .json allowed")
    file_id = str(uuid.uuid4()) + suffix
    path = UPLOAD_DIR / file_id
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"file_id": file_id, "filename": file.filename}


def _run_training_job(job_id: str, req: TrainRequest) -> None:
    train_path = UPLOAD_DIR / req.train_file_id
    # Train into a temp dir; on success rotate: old latest -> previous, new -> latest (only 2 slots).
    output_dir = MODELS_DIR / f"_tmp_{job_id}"
    output_dir.mkdir(parents=True, exist_ok=True)
    TRAINING_JOBS[job_id]["model_name"] = LATEST_MODEL_NAME
    TRAINING_JOBS[job_id]["total_epochs"] = req.num_epochs
    try:
        from config.model_config import HydraModelConfig
        from training import HydraTrainer

        pretrained_dir = None
        if getattr(req, "pretrained_model_name", None) and str(req.pretrained_model_name).strip():
            pretrained_dir = _resolve_model_dir(str(req.pretrained_model_name).strip())
            if pretrained_dir is None:
                raise ValueError(f"pretrained_model_name '{req.pretrained_model_name}' not found or invalid. Use 'latest' or 'previous'.")

        encoder_path = _resolve_encoder_to_local_path(req.encoder_name)
        is_local = Path(encoder_path).exists()
        if not is_local:
            TRAINING_JOBS[job_id]["message"] = "Downloading encoder (use local encoder to skip)…"
        batch_size = TRAINING_JOBS[job_id].get("batch_size")
        if batch_size is None:
            batch_size = _suggested_batch_size(TRAINING_JOBS[job_id].get("device") or "cpu")
        config = HydraModelConfig(
            encoder_name=encoder_path,
            enabled_heads=list(req.heads_to_train),
            batch_size=batch_size,
            max_length=req.max_length,
            num_epochs=req.num_epochs,
            num_workers=max(0, getattr(req, "num_workers", 0)),
            max_samples=getattr(req, "max_samples", None),
            use_streaming=getattr(req, "use_streaming", False),
            gradient_accumulation_steps=max(1, getattr(req, "gradient_accumulation_steps", 1)),
            save_best_to_disk=getattr(req, "save_best_to_disk", True),
            learning_rate=req.learning_rate,
            warmup_ratio=getattr(req, "warmup_ratio", 0.1),
            lr_scheduler=getattr(req, "lr_scheduler", "linear"),
            verbose=req.verbose,
            use_amp=req.use_amp,
            entity_class_weight=req.entity_class_weight,
            val_ratio=max(0.0, min(1.0, getattr(req, "val_ratio", 0.15))),
            min_val_samples=max(0, getattr(req, "min_val_samples", 5)),
        )

        train_encoder = req.train_encoder
        if len(req.heads_to_train) == 1 and train_encoder:
            train_encoder = False
            TRAINING_JOBS[job_id]["message"] = "Single-head training: encoder frozen to preserve shared representation."
        TRAINING_JOBS[job_id]["train_encoder"] = train_encoder

        _MAX_LOSS_HISTORY = 200
        def progress_cb(epoch: int, total: int, loss: float, metrics: Dict) -> None:
            TRAINING_JOBS[job_id]["current_epoch"] = epoch
            TRAINING_JOBS[job_id]["total_epochs"] = total
            TRAINING_JOBS[job_id]["latest_loss"] = loss
            TRAINING_JOBS[job_id]["latest_accuracy"] = metrics.get("accuracy", 0)
            TRAINING_JOBS[job_id]["latest_precision"] = metrics.get("precision", 0)
            TRAINING_JOBS[job_id]["latest_recall"] = metrics.get("recall", 0)
            TRAINING_JOBS[job_id]["latest_f1"] = metrics.get("f1", 0)
            TRAINING_JOBS[job_id]["latest_val_f1"] = metrics.get("val_f1")
            hist = TRAINING_JOBS[job_id].get("loss_history", []) + [loss]
            TRAINING_JOBS[job_id]["loss_history"] = hist[-_MAX_LOSS_HISTORY:]
            em = TRAINING_JOBS[job_id].get("epoch_metrics", []) + [metrics]
            TRAINING_JOBS[job_id]["epoch_metrics"] = em[-_MAX_LOSS_HISTORY:]
            TRAINING_JOBS[job_id]["message"] = "Training…" if epoch < total else "Done"
            TRAINING_JOBS[job_id]["last_log_line"] = metrics.get("log_line", "")

        trainer = HydraTrainer(
            config=config,
            train_path=str(train_path),
            output_dir=str(output_dir),
            heads_to_train=req.heads_to_train,
            train_encoder=train_encoder,
            progress_callback=progress_cb,
            pretrained_model_dir=str(pretrained_dir) if pretrained_dir else None,
        )
        import torch
        train_device = torch.device(TRAINING_JOBS[job_id]["device"])
        TRAINING_JOBS[job_id]["message"] = "Training epoch 1…"
        metrics = trainer.train(device=train_device)
        TRAINING_JOBS[job_id]["status"] = "completed"
        TRAINING_JOBS[job_id]["message"] = "Completed"
        TRAINING_JOBS[job_id]["final_metrics"] = metrics

        # Rotate: previous is removed, current latest -> previous, new model -> latest (2-slot cap).
        latest_dir = MODELS_DIR / LATEST_MODEL_NAME
        previous_dir = MODELS_DIR / PREVIOUS_MODEL_NAME
        if previous_dir.exists():
            shutil.rmtree(previous_dir, ignore_errors=True)
        if latest_dir.exists():
            shutil.move(str(latest_dir), str(previous_dir))
        shutil.move(str(output_dir), str(latest_dir))
    except Exception as e:
        TRAINING_JOBS[job_id]["status"] = "failed"
        TRAINING_JOBS[job_id]["error"] = str(e)
    finally:
        if output_dir.exists():
            shutil.rmtree(output_dir, ignore_errors=True)
        if getattr(req, "delete_upload_after_training", False):
            try:
                if train_path.exists():
                    train_path.unlink()
            except Exception:
                pass


@app.post("/train")
def start_training(req: TrainRequest):
    """Start training in background. Batch size is set automatically from CPU/GPU. Returns job_id; poll GET /train/status/{job_id} for progress."""
    if not (MIN_EPOCHS <= req.num_epochs <= MAX_EPOCHS):
        raise HTTPException(400, f"num_epochs must be between {MIN_EPOCHS} and {MAX_EPOCHS}")
    if not (MIN_TRAIN_MAX_LENGTH <= req.max_length <= MAX_TRAIN_MAX_LENGTH):
        raise HTTPException(400, f"max_length must be between {MIN_TRAIN_MAX_LENGTH} and {MAX_TRAIN_MAX_LENGTH}")
    # output_name is ignored; we always save to 'latest' and rotate (previous, latest)
    nw = getattr(req, "num_workers", 0)
    if not isinstance(nw, int) or nw < 0 or nw > MAX_NUM_WORKERS:
        raise HTTPException(400, f"num_workers must be between 0 and {MAX_NUM_WORKERS}")
    max_samp = getattr(req, "max_samples", None)
    if max_samp is not None and (not isinstance(max_samp, int) or max_samp < 1):
        raise HTTPException(400, "max_samples must be a positive integer or null")
    vr = getattr(req, "val_ratio", 0.15)
    if not isinstance(vr, (int, float)) or vr < 0 or vr > 1:
        raise HTTPException(400, "val_ratio must be between 0 and 1")
    mvs = getattr(req, "min_val_samples", 5)
    if not isinstance(mvs, int) or mvs < 0:
        raise HTTPException(400, "min_val_samples must be a non-negative integer")
    # Validate device so user gets 400 before job starts
    _resolve_device(getattr(req, "device", "auto"))
    train_path = UPLOAD_DIR / req.train_file_id
    if not train_path.exists():
        raise HTTPException(404, f"Upload not found: {req.train_file_id}")

    from config import CATEGORY_IDS
    for h in req.heads_to_train:
        if h not in CATEGORY_IDS:
            raise HTTPException(400, f"Unknown head: {h}")
    if getattr(req, "pretrained_model_name", None) and str(req.pretrained_model_name).strip():
        if _resolve_model_dir(req.pretrained_model_name) is None:
            raise HTTPException(404, f"Pretrained model not found: {req.pretrained_model_name}. Use 'latest' or 'previous' (GET /models).")

    job_id = str(uuid.uuid4())
    # Resolve device early so UI can show "Training on GPU/CPU"
    import torch
    _dev = (getattr(req, "device", None) or "auto").strip().lower()
    if _dev == "cuda":
        _resolved = "cuda" if torch.cuda.is_available() else "cpu"
    elif _dev == "cpu":
        _resolved = "cpu"
    else:
        _resolved = "cuda" if torch.cuda.is_available() else "cpu"
    auto_batch_size = _suggested_batch_size(_resolved)
    TRAINING_JOBS[job_id] = {
        "status": "running",
        "message": "Loading encoder and model…",
        "current_epoch": 0,
        "total_epochs": req.num_epochs,
        "train_encoder": req.train_encoder,
        "heads_to_train": req.heads_to_train,
        "device": _resolved,
        "batch_size": auto_batch_size,
        "latest_loss": None,
        "latest_accuracy": None,
        "latest_precision": None,
        "latest_recall": None,
        "latest_f1": None,
        "latest_val_f1": None,
        "loss_history": [],
        "epoch_metrics": [],
        "last_log_line": "",
        "final_metrics": None,
        "model_name": None,
        "error": None,
    }
    thread = threading.Thread(target=_run_training_job, args=(job_id, req))
    thread.daemon = True
    thread.start()
    return {"job_id": job_id, "message": "Training started. Poll GET /train/status/" + job_id}


@app.get("/train/status/{job_id}")
def training_status(job_id: str):
    """Return current training progress: status, epochs, loss, accuracy, error if failed."""
    if job_id not in TRAINING_JOBS:
        raise HTTPException(404, f"Job not found: {job_id}")
    return TRAINING_JOBS[job_id]


@app.post("/detect", response_model=List[EntityResult])
def detect(req: DetectRequest):
    """Run detection. Input: 'text' and/or 'json'. If both, 'text' is used. From JSON we take first of: text, content, body, data, input."""
    text = (req.text or "").strip()
    if not text and req.json is not None:
        text = _text_from_json(req.json) or ""
    if not text:
        raise HTTPException(400, "Provide 'text' or 'json' with a text-like field (e.g. text, content, body, data, input).")
    if len(text) > MAX_DETECT_TEXT_LENGTH:
        raise HTTPException(400, f"text length must be at most {MAX_DETECT_TEXT_LENGTH} characters")
    from config import CATEGORY_IDS
    if req.active_heads:
        bad = [h for h in req.active_heads if h not in CATEGORY_IDS]
        if bad:
            raise HTTPException(400, f"Unknown head(s): {bad}. Valid heads: {list(CATEGORY_IDS)}")
    active = set(req.active_heads) if req.active_heads else None

    use_xgboost_only = getattr(req, "use_xgboost_only", False)
    if use_xgboost_only:
        try:
            from approach3.inference.loader import load_xgboost_models
            from approach3.inference.xgboost_pipeline import run_xgboost_only, gate_predict
            xgb_dir = MODELS_DIR / "xgboost"
            xgboost_models = load_xgboost_models(xgb_dir)
            if getattr(req, "use_xgboost_gate", False) and xgboost_models.get("gate"):
                if gate_predict(text, xgboost_models) == 0:
                    return []
            results = run_xgboost_only(
                text=text,
                xgboost_models=xgboost_models,
                active_heads=active,
                threshold_parallel=req.threshold,
                apply_keep_drop=True,
            )
            return [EntityResult(**r) for r in results]
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning("XGBoost-only detection failed: %s", e)
            raise HTTPException(503, f"XGBoost-only detection failed: {e}")

    if req.model_name not in ALLOWED_MODEL_NAMES:
        raise HTTPException(400, "model_name must be 'latest' or 'previous'")
    model_dir = _resolve_model_dir(req.model_name)
    if model_dir is None:
        raise HTTPException(404, f"Model not found: {req.model_name}. Check saved_models folder.")

    from inference import HydraDetector
    detector = HydraDetector(str(model_dir))
    results = detector.detect(
        text=text,
        active_heads=active,
        threshold=req.threshold,
    )
    if getattr(req, "use_approach3", False):
        try:
            from approach3.inference.loader import load_xgboost_models
            from approach3.inference.xgboost_pipeline import run_approach3, gate_predict
            xgb_dir = MODELS_DIR / "xgboost"
            xgboost_models = load_xgboost_models(xgb_dir)
            if getattr(req, "use_xgboost_gate", False) and xgboost_models.get("gate"):
                if gate_predict(text, xgboost_models) == 0:
                    return []
            results = run_approach3(
                text=text,
                hydra_results=results,
                xgboost_models=xgboost_models,
                active_heads=active,
                threshold_parallel=req.threshold,
            )
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning("Approach 3 (XGBoost) failed, returning Hydra-only results: %s", e)
    else:
        # Hydra-only: same span from multiple heads (e.g. PCI + Finance) -> keep one (higher score)
        if results:
            from approach3.inference.xgboost_pipeline import _dedupe_cross_category
            results = _dedupe_cross_category(results)
    return [EntityResult(**r) for r in results]


@app.post("/embed")
def embed(req: EmbedRequest):
    """Encoder-only embeddings for RAG. Input: 'text', 'texts', and/or 'json'. JSON: object (one text) or array of objects (one text per item)."""
    if req.model_name not in ALLOWED_MODEL_NAMES:
        raise HTTPException(400, "model_name must be 'latest' or 'previous'")
    model_dir = _resolve_model_dir(req.model_name)
    if model_dir is None:
        raise HTTPException(404, f"Model not found: {req.model_name}. Check saved_models folder.")
    texts = []
    if req.texts:
        texts = list(req.texts)
    if req.text and isinstance(req.text, str) and req.text.strip():
        texts.append(req.text.strip())
    if req.json is not None:
        from_texts = _texts_from_json(req.json)
        for t in from_texts:
            if t and t not in texts:
                texts.append(t)
    if not texts:
        raise HTTPException(400, "Provide 'text', 'texts', or 'json' with text-like field(s) (e.g. text, content, body).")
    pooling = (req.pooling or "mean").strip().lower()
    if pooling not in ("mean", "cls"):
        pooling = "mean"
    from inference import HydraDetector
    detector = HydraDetector(str(model_dir))
    embeddings = detector.embed(texts=texts, pooling=pooling)
    dim = len(embeddings[0]) if embeddings else 0
    return {"embeddings": embeddings, "dim": dim, "pooling": pooling, "num_texts": len(embeddings)}


@app.get("/models/{model_name}/heads")
def get_model_heads(model_name: str):
    """Return which heads (categories) this model has. model_name: 'latest' or 'previous'."""
    if model_name not in ALLOWED_MODEL_NAMES:
        raise HTTPException(400, "model_name must be 'latest' or 'previous'")
    model_dir = _resolve_model_dir(model_name)
    if model_dir is None:
        raise HTTPException(404, f"Model not found: {model_name}")
    import torch
    ckpt = torch.load(model_dir / "hydra.pt", map_location="cpu", weights_only=True)
    cats = list(ckpt["config"].get("category_entities", {}).keys())
    return {"heads": cats}

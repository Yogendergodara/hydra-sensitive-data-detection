# Hydra: multi-head sensitive data detection (PII · PCI · PHI · Finance · Secrets)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/HF_Transformers-MuRIL-FFD21E?logo=huggingface&logoColor=black)
![XGBoost](https://img.shields.io/badge/XGBoost-filter_layer-337AB7)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

A personal research project: **one shared language-model encoder with seven detection "heads"**,
like the mythical Hydra. Each head finds one kind of sensitive data in text and marks the exact
characters, so the same model can find an Aadhaar number, a card number, a diagnosis and an API key
in one pass. You choose which heads to run.

It is built for **Indian and multilingual text** (MuRIL encoder, trained first on 11 Indian
languages) and covers Indian identifiers such as Aadhaar, PAN, UPI IDs, ABHA health IDs, GSTIN and IFSC codes,
alongside the usual international ones.

## The seven heads

| Head | Finds | Example labels |
|---|---|---|
| `pii` | Personal data | name, email, phone, address, date of birth, Aadhaar, PAN, passport |
| `pci` | Payment card data | card number, CVV, expiry, cardholder name, UPI ID |
| `phi` | Health data | patient name, medical record number, diagnosis, ICD-10 code, ABHA ID |
| `finance` | Financial data | bank account, IFSC, IBAN, SWIFT, GSTIN, transaction ID, salary |
| `conditional` | Classification markers | confidential, internal, restricted, proprietary |
| `secrets` | Credentials | API key, password, token, private key, connection string, AWS keys |
| `custom` | Your own entities | anything you train it on |

The full label list is in [`config/categories.py`](config/categories.py).

## Architecture

```mermaid
flowchart LR
    T[Input text] --> W[Sliding windows<br/>long documents<br/>are never truncated]
    W --> E[Shared encoder<br/>MuRIL Large, 1024-d]
    E --> H1[pii head]
    E --> H2[pci head]
    E --> H3[phi head]
    E --> H4[finance head]
    E --> H5[conditional head]
    E --> H6[secrets head]
    E --> H7[custom head]
    H1 & H2 & H3 & H4 & H5 & H6 & H7 --> M[Merge overlapping spans]
    M --> R[Results<br/>category, label, span,<br/>start, end, score]
```

- **One encoder, many heads.** The expensive part (the encoder) runs once per window; each head is a
  small span classifier on top of it. Adding a category means adding a head, not another model.
- **Span-level output.** Each head scores candidate spans (up to 8 tokens) using their start and end
  token representations, so results point to exact character offsets.
- **Same hidden size everywhere.** Heads are built to the encoder's hidden size, and the model refuses
  to load if they don't match.

### Optional second stage: "Approach 3" with XGBoost

To cut false positives, detections can go through a layer of 11 small XGBoost models:

```mermaid
flowchart LR
    T[Text] --> G{Gate<br/>is this document<br/>sensitive at all?}
    G -- no --> X[Return nothing]
    G -- yes --> HY[Hydra heads]
    G -- yes --> P[5 XGBoost span models<br/>one per head]
    HY --> MG[Merge<br/>same category: higher score wins]
    P --> MG
    MG --> D[Cross-category dedupe]
    D --> K[5 keep/drop models<br/>keep or drop each finding]
    K --> O[Final results]
```

The keep/drop models are trained on Hydra's own mistakes: Hydra is run on labelled data, each
prediction is marked right or wrong, and XGBoost learns which kind of finding to drop.
Each stage can be switched on per request (`use_approach3`, `use_xgboost_gate`, `use_xgboost_only`).

## Training pipeline

`run_auto_train.py` runs everything with no manual steps:

| Phase | What happens | Data |
|---|---|---|
| **1** | Train the encoder and all 7 heads, one language after another | [Naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam) Indic NER, 11 languages |
| **2** | Freeze the encoder and fine-tune the pii, pci, phi, finance and secrets heads one at a time | Per-category balanced JSONL datasets |
| **3** | Train the XGBoost gate, 5 span models, then generate the keep/drop dataset and train 5 keep/drop models | Same datasets plus Hydra's predictions |

Training details: AdamW with warmup and a linear, cosine or plateau schedule; class-weighted loss so
rare entity labels still learn; a 15% validation split with early stopping and the best checkpoint
kept by F1; optional mixed precision. Data loading runs on CPU workers while the model trains on an
NVIDIA GPU when one is available, and everything falls back to CPU otherwise.

## Quick start

```bash
git clone https://github.com/Yogendergodara/hydra-sensitive-data-detection.git
cd hydra-sensitive-data-detection
pip install -r requirements.txt
python scripts/download_default_model.py   # MuRIL Large into downloaded_models/ (one time, for offline use)
```

### Train

Datasets and trained models are **not stored in this repository** (they are several GB). Put
Naamapadam under `datasets/naamapadam/` and the per-category files under `datasets/balanced/`
(paths are in [`config/dataset_paths.py`](config/dataset_paths.py)), then:

```bash
python run_auto_train.py                 # Phase 1 + 2 + 3
python run_auto_train.py --no-xgboost    # skip Phase 3
python run_auto_train.py --xgboost-fast  # Phase 3 on smaller samples
python scripts/check_gpu.py              # confirm PyTorch can see the GPU
```

To use an encoder you already have on disk: `OFFLINE_ENCODER_PATH=downloaded_models/muril-large-cased python run_auto_train.py`.

Training data format (JSON, or CSV with `text` and `spans` columns):

```json
[
  {
    "text": "Contact john@example.com or 555-123-4567.",
    "spans": [
      { "start": 8, "end": 24, "label": "EMAIL" },
      { "start": 28, "end": 40, "label": "PHONE" }
    ]
  }
]
```

### Run the API and dashboard

```bash
python run_api.py
```

- Dashboard: http://127.0.0.1:8050/ (upload data, choose heads, train, detect, embed)
- Interactive API docs: http://127.0.0.1:8050/docs

```bash
curl -X POST http://127.0.0.1:8050/detect \
  -H "Content-Type: application/json" \
  -d '{"text": "My PAN is ABCDE1234F and my card is 4111 1111 1111 1111", "active_heads": ["pii", "pci"]}'
```

Each result has the form `{"category", "label", "span", "start", "end", "score"}`.

| Endpoint | Purpose |
|---|---|
| `POST /detect` | Find sensitive spans; choose heads, threshold, and the XGBoost stages |
| `POST /upload`, `POST /train`, `GET /train/status/{id}` | Upload a dataset and train selected heads in the background |
| `POST /embed` | Encoder-only embeddings (mean or CLS pooling) for search and RAG |
| `GET /models`, `GET /models/{name}/heads` | Two model slots, `latest` and `previous`, for quick rollback |
| `GET /categories`, `GET /device`, `GET /health` | Metadata, CPU/GPU info, health check |

### Docker

```bash
docker compose up api                          # API on port 8050, mounts ./saved_models
docker compose --profile train run --rm train  # GPU training (needs the NVIDIA container toolkit)
```

Put a trained model in `saved_models/latest/` before starting the API container.

## Status and limitations

- **Accuracy is not yet measured.** The repository has no stored evaluation results, so it makes no
  accuracy claim. The trainer reports precision, recall and F1 on the validation split during each run.
- There are no automated tests yet.
- Known design weaknesses and planned fixes (context features for XGBoost, per-head thresholds,
  label overlap between PCI and finance) are written up in
  [`docs/ARCHITECTURE_AND_ACCURACY.md`](docs/ARCHITECTURE_AND_ACCURACY.md).

## Project layout

```
config/             categories and labels, model settings, dataset paths
model/              encoder, span head, Hydra model (1 encoder + 7 heads)
data/               JSON/CSV/JSONL loaders, streaming dataset, collate
training/           trainer: loss, scheduler, validation, early stopping
inference/          HydraDetector: sliding windows, span merging, embeddings
approach3/          XGBoost gate, per-head span models, keep/drop filter
api/                FastAPI app
dashboard/          single-page web UI
scripts/            encoder download, GPU check, Naamapadam conversion, keep/drop dataset generation
run_auto_train.py   full training pipeline (Phase 1 to 3)
run_api.py          start the API and dashboard
Dockerfile, Dockerfile.train, docker-compose.yml
```

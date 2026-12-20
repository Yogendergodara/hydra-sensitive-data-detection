# Architecture in Use & How to Improve Accuracy

## 1. Architecture We Are Using

### High-level

- **Hydra (neural):** One encoder (MuRIL Large, 1024-d) + **7 fixed span heads** (pii, pci, phi, finance, conditional, secrets, custom). Each head does span-level NER for its category. Sliding-window over text; no truncation of long docs.
- **Approach 3 (XGBoost):** Optional **gate** (doc-level: sensitive or not) → **Hydra** + **5 XGBoost parallel** classifiers (one per head: pii, pci, phi, finance, secrets) → **merge** (Hydra + XGBoost, same-category overlap → higher score) → **cross-category dedupe** (overlapping spans from different heads → one result, higher score) → **keep_drop** (5 binary models: keep or drop each finding). Output format is the same as Hydra.

### Training pipeline (run_auto_train.py)

| Phase | What | Device (hybrid) |
|-------|------|------------------|
| **Phase 1** | Train all 7 Hydra heads on 11 Naamapadam languages (chained); encoder trained | CPU (data load) + NVIDIA GPU (model) when available |
| **Phase 2** | Train 5 heads one-by-one on balanced per-head JSONL; encoder frozen | Same hybrid |
| **Phase 3** | Train XGBoost: gate, 5 parallel, generate keep_drop CSVs, train 5 keep_drop | CPU (XGBoost runs on CPU) |

**Hybrid training:** Data loading (tokenization, batching) runs on **CPU** (DataLoader with `num_workers`). Model forward/backward and optimizer run on **NVIDIA GPU** when available (PyTorch uses **CUDA** to talk to the NVIDIA GPU). If no GPU is detected, everything runs on CPU.

### Inference flow

1. **Gate (optional):** If enabled and model exists → predict doc-level. If “not sensitive” → return `[]`.
2. **Hydra:** `HydraDetector.detect(text)` → list of spans (category, label, start, end, span, score). Uses NVIDIA GPU if available (CUDA).
3. **Approach 3:** For each head, enumerate word-spans → span features (regex, length, hydra_score, category) → XGBoost parallel → merge with Hydra → cross-category dedupe → keep_drop → final list.

### Where “NVIDIA GPU” appears in code

- **Training:** `run_auto_train.py` sets `device = torch.device("cuda", 0)` when `torch.cuda.is_available()`. That **is** using the NVIDIA GPU; CUDA is the interface PyTorch uses for NVIDIA. Logs say “NVIDIA GPU” for clarity.
- **Inference:** `inference/detector.py` uses `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` — again, NVIDIA GPU when available.

---

## 2. Potential Flaws in the Architecture

| Flaw | Where | Impact | Fix / direction |
|------|--------|--------|------------------|
| **No surrounding context for XGBoost** | `approach3/features.py`: span features use only the span text (and hydra_score, category). No left/right context. | XGBoost can’t use “next to PERSON” or “inside sentence about medical” → lower accuracy on ambiguous spans. | Add context-window features (e.g. 5 words left/right, or bag-of-words in window) and possibly doc-level flags (has_medical_terms, etc.). |
| **Gate is doc-level only** | Gate predicts “sensitive vs not” for the whole document. | Short or mixed documents may be over-filtered or under-filtered. | Optionally add a paragraph/sentence-level gate or tune gate threshold. |
| **Cross-category dedupe: “higher score wins”** | `_dedupe_cross_category`: when two heads flag the same span (e.g. PCI vs finance), we keep the one with higher score. | Category label can be arbitrary (e.g. always PCI) even when finance might be more appropriate. | Consider keeping both with a “primary_category” or training a small classifier to pick category for overlapping spans. |
| **Keep_drop depends on Hydra** | Keep_drop is trained from Hydra predictions vs gold (keep/drop). | If Hydra is biased, keep_drop can reinforce that bias. | Use balanced keep_drop data; optionally include XGBoost-only findings in keep_drop training. |
| **Phase 2 encoder frozen** | Encoder is frozen in Phase 2; only heads are trained. | Good for stability but limits adaptation to domain-specific language in Phase 2 data. | Optionally unfreeze encoder for last 1–2 epochs with very small LR, or use a separate “Phase 2b” with unfrozen encoder and low LR. |
| **Single threshold for all heads** | One detection threshold for Hydra (and one for XGBoost parallel). | Some heads (e.g. secrets) may need different sensitivity. | Use per-head thresholds (config or API params). |
| **No explicit label hierarchy** | PII/PCI/PHI/finance/secrets are flat. | Overlap (e.g. “card number” as PCI and finance) is handled only by dedupe, not by hierarchy. | Optional: define a small hierarchy or “primary_category” rules for known overlaps. |

---

## 3. Changes to Improve Accuracy

### Already in place (current code)

- **Hybrid training:** CPU (data) + NVIDIA GPU (model) for max throughput and stability.
- **Validation and early stopping:** `val_ratio=0.1`, `early_stopping_patience=2` in auto_train for better checkpoint selection.
- **5 epochs** for Hydra (Phase 1 and 2); differential LR (encoder 2e-5, heads 1e-3).
- **Cross-category dedupe** to avoid duplicate spans from multiple heads.
- **Keep_drop** to filter false positives after merge.

### Recommended next steps (in order of impact)

1. **Add contextual features for XGBoost (Approach 3)**  
   For each span, add features from a fixed context window (e.g. 10 words left, 10 words right): word count, presence of keywords (medical, financial, etc.), and optionally a small context embedding. This addresses the “no context” flaw and can noticeably improve precision/recall for Approach 3.

2. **Per-head thresholds**  
   Allow different detection thresholds per head (e.g. lower for secrets, higher for PII) in config and in the API. Tune on a dev set.

3. **More Phase 2 data and balance**  
   Ensure each head has enough and balanced examples; oversample rare entities if needed. Improves both Hydra and XGBoost.

4. **Optional encoder fine-tuning in Phase 2**  
   Unfreeze encoder for the last 1 epoch with a small LR (e.g. 1e-5) to adapt slightly to domain without forgetting Phase 1.

5. **Gate threshold and calibration**  
   Expose gate probability threshold in config; tune so that recall on “sensitive” docs stays high while reducing unnecessary full pipeline runs.

6. **Label/category for overlapping spans**  
   When cross-category dedupe keeps one span, optionally run a tiny classifier or rule set to choose the best category (e.g. “credit card” → PCI when in payment context) instead of “higher score wins” only.

Implementing (1) and (2) gives the largest accuracy gain for the current architecture; the rest refine behavior and robustness.

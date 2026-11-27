# DECISIONS

Locked decisions D01-D17 were fixed in the plan (HANDOFF_PLAN.md section 4) and are copied here.
Add new decisions below as D18, D19, ... with date, decision, reason.

| ID | Decision | Reason |
|---|---|---|
| D01 | Primary target: humanitarian category from HF config `humanitarian` (official train/dev/test). Secondary: `informative`. Keep all 8 classes as the primary label set; report counts; use class weights; **do not silently merge classes** (optionally report a merged-class view as an extra). | Handout requires one primary objective kept identical across all configurations. |
| D02 | Unit of analysis = **tweet-image pair**, key `pair_key = f"{tweet_id}_{image_id}"` (the HF `image_id` already looks like `<tweet_id>_<n>`; verify and use whatever is unique). | Labels are pair-level; guarantees row alignment. |
| D03 | Use official splits untouched. Audit leakage and duplicates, report them, and run a **dedup-sensitivity evaluation** (test rows removed if normalised text or image hash occurs in train) as an extra. | Honest evaluation without changing the official protocol. |
| D04 | Text features: `sentence-transformers/all-mpnet-base-v2`, **768-d**, L2-normalised, on lightly cleaned text. | Strong frozen embedder; allowed by handout. |
| D05 | Image features: **CLIP ViT-B/32** image encoder, **512-d**, L2-normalised. A pair with an unreadable/missing image is dropped from **all** configurations so every config uses identical rows (log how many). | Keeps unimodal vs multimodal comparable. |
| D06 | Ablation extractors: **TF-IDF** (word 1-2 grams, `max_features=20000`, fit on train only) for text and **ResNet-50** (2048-d, ImageNet) for images. Primary pair stays mpnet + CLIP. | Shows representation-cost trade-off; TF-IDF is the cheap triage baseline and runs without internet to HF. |
| D07 | Same classifier families on both modalities: **Logistic Regression** (class_weight balanced, C chosen on dev from a grid) and a **small MLP** (1 hidden layer, weighted cross-entropy, early stop on dev, **5 seeds**). Scaling (if used) fit on train only. If torch is too heavy in the sandbox use sklearn `MLPClassifier` and log it. | Comparable, standard, cheap. |
| D08 | Metrics: **macro-F1 (primary)**, accuracy, weighted-F1, per-class precision/recall/F1, confusion matrix, **bootstrap 95% CI** (1000 resamples on test). Save **train out-of-fold (5-fold), dev and test class probabilities** for every model. | Imbalanced data; Person 2 needs probabilities for late fusion/stacking. |
| D09 | Hyperparameters and model choice use **dev only**; test is scored once for final reporting. | No test leakage. |
| D10 | Timing: extraction total and per-sample (log hardware, batch size, device); LR/MLP fit time and predict time (median of 3 runs); also time ~200 samples **on CPU** for each encoder to estimate triage cost when no GPU is available. | Handout requires execution time; triage argument depends on image cost. |
| D11 | Global seed 42 everywhere; MLP uses seeds 42-46. | Reproducibility. |
| D12 | Features saved as `.npy` (float32, or float16 if a file would exceed ~90 MB), with `features/index.csv` and `features/manifest.json` (SHA-256, shape, dtype, row order, extractor, version). Never commit raw images. Files over 90 MB are split into parts listed in the manifest. | GitHub 100 MB file limit. |
| D13 | Build on synthetic data here; real extraction in one Colab notebook run by the user; Colab commits features to GitHub. | Network constraints (huggingface.co unreachable from sandbox, no GPU, Claude cannot run Colab). |
| D14 | Class imbalance handled by **class weights**, no oversampling in baselines. | Keeps baselines simple and comparable. |
| D15 | Features are extracted for the **union of pairs across humanitarian and informative configs**, in one master table, so both tasks and Person 2 share one feature store. Label files are separate per task and split and reference `pair_key`. | Avoids duplicate extraction; guarantees alignment. |
| D16 | Cleaning text for neural embedding is **light** (strip URLs, @mentions, RT marker, normalise whitespace, keep hashtag words by dropping the `#`, keep emoji as-is or convert via `emoji.demojize` - choose by checking encoder behaviour, log choice). TF-IDF uses stronger normalisation (lowercase, stopwords kept off by default, tokenizer on word characters). Both documented side by side. | Embedders work best on natural text; TF-IDF needs normalisation. |
| D17 | Add **per-event macro-F1** breakdown and error analysis (top confusions, saved misclassified examples) as extras. | Above-and-beyond for the interpretation criteria. |

## New decisions (Chunk 0 onward)

| ID | Date | Decision | Reason |
|---|---|---|---|
| D18 | 2026-11-27 | `.gitignore` allows PNG files only under `results/figures/`; all other `*.png`, `*.jpg`, `*.jpeg` and model weight formats (`*.pt, *.pth, *.bin, *.safetensors, *.ckpt`) are ignored. | Plan section 5 requires raw images and weights to stay out of git while keeping figures. |
| D19 | 2026-11-27 | GitHub token is passed per command through a temporary `http.extraheader` and is never stored in `.git/config`, any file, commit or log. | Plan section 0 item 7 (no secrets in the repo). The user must revoke the token after use. |
| D20 | 2026-11-27 | Configuration lives in `configs/config.yaml` (seed, paths, model names, grids). Code reads it through `src/crisismmd/config.py`; no magic numbers in scripts. | One source of truth for reproducibility. |
| D21 | 2026-11-27 | MLP backend is **sklearn `MLPClassifier`** (supports `sample_weight`, verified on scikit-learn 1.9.1), used both in the sandbox and for final results. Early stopping on dev is done with a `partial_fit` loop scored on dev (not sklearn's internal split). `torch` is needed only for neural feature extraction on Colab. | Baselines run in the sandbox from pushed features (plan section 2); torch with CUDA deps is too heavy for the sandbox. D07 explicitly allows this fallback. One backend everywhere keeps results reproducible. |
| D22 | 2026-11-27 | Sandbox hardware recorded: 1 CPU core, ~3 GB RAM, ~9 GB free disk, no GPU; `huggingface.co` unreachable, `pypi.org` and `github.com` reachable. Installed here: numpy, pandas, scipy, scikit-learn, pyyaml, tqdm, matplotlib, seaborn, pillow, imagehash, emoji, pytest, nbformat, jupyter. **Colab-only:** torch, torchvision, sentence-transformers, open_clip_torch, transformers, datasets, huggingface_hub, model weights, raw image download. Added `requirements-core.txt` for the sandbox. | Honest record of what can be tested where (D13). Sandbox timing numbers must never be reported as GPU timings. |
| D23 | 2026-11-27 | Success rule for "modality A better than B": bootstrap 95% CIs on test macro-F1 must not overlap, or the gap must hold across all 5 MLP seeds; otherwise report "no clear difference". | Avoids over-claiming from noisy point estimates. |
| D24 | 2026-11-27 | Error-analysis examples shown in reports are text-only with @mentions stripped; raw images are never shown or committed. | Privacy and sensitive-content policy (docs/01 section 10). |
| D25 | 2026-11-27 | Read class names and label-index order from the loaded dataset's `ClassLabel` metadata, and verify it against the published CrisisMMD card; fail clearly on mismatch instead of silently remapping integer labels. | Prevents label-index drift between training, evaluation, saved probabilities and Person 2's fusion pipeline. |


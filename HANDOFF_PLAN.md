# HANDOFF_PLAN.md — Person 1 (Phase 1) master plan

> **Read this whole file first.** It is written so a fresh Claude session can continue Person 1's work with no other context. Check `PROGRESS.md` for the current state, then continue from the first chunk that is not marked DONE.

Last updated: 2026-11-27 · Status when written: **plan finished, no chunk executed yet** (repo contained only this plan and tracking files).

---

## 0. How to use this file (instructions to the next Claude)

1. Read sections 1-4 (context, constraints, standing instructions, decisions).
2. Open `PROGRESS.md`. Continue at the first chunk not marked DONE (section 8).
3. Push to GitHub after every substantive file and at the end of every chunk (section 7).
4. Update `PROGRESS.md`, `DECISIONS.md`, `HANDOFF.md`, `CHANGELOG.md` at the end of every chunk.
5. **Do not ask the user project questions.** Make the decision that maximises the rubric, log it in `DECISIONS.md` with the reason, and continue. Only ask the user for things only they can do (section 12).
6. If a plan assumption turns out false against the real data, adapt, log a new decision `D1x`, and carry on.
7. The GitHub token is **not** stored in this repo. Ask the user for a fresh one (or check `git remote -v` / `~/.git-credentials` if the sandbox still has it). Never write a token into any file, commit, notebook output, or log. Remind the user to revoke old tokens.

---

## 1. Project context

- Course: **DS311 Data Mining (2+1), NUST SEECS, BSDS-02 Fall 2026**, instructor **Dr. Rabia Irfan**. Lab Project / Complex Engineering Activity (CEA), 30 marks, CLO 4. Announced Week 5, due Week 16.
- Central question: **does combining modalities give a meaningful advantage over each modality alone**, and is the extra complexity justified?
- Dataset: **CrisisMMD v2.0** (Alam et al., ICWSM 2018), multimodal Twitter data from natural disasters (tweet text + attached image per tweet-image pair), CC BY-NC-SA 4.0.
  - Source: https://crisisnlp.qcri.org/crisismmd · Hugging Face mirror: `QCRI/CrisisMMD`
  - Not in the handout's suggested pool, so it **needs instructor approval before implementation** (user's job, section 12).
- Primary mining task: **humanitarian category classification**. Secondary: **informative vs not informative**.
- Two people. **The user is Person 1.** Person 2 (a teammate with their own Claude) does fusion, missing-modality, complexity analysis, engineering decision, final plots, docs and demo.
- Both must be able to defend the whole pipeline in a 7-10 minute demonstration plus questions; individual marks can be adjusted from the answers.

### Person 1 scope (Task Distribution, Phase 1)
1. Problem Formulation · 2. Dataset Auditing · 3. Modality 1 Preprocessing · 4. Modality 2 Preprocessing · 5. Feature Validation · 6. Unimodal Modelling · 7. Baseline Evaluation · plus the **Handover to Person 2**.

**Coordination rule from the task split:** Person 1 must finalise and validate both feature sets; Person 2 must not have to redo preprocessing. Features must be right the first time.

### Rubric lines Person 1 drives (total share of the 30 marks)
| Rubric component | Weight | Person 1 role |
|---|---|---|
| Dataset Understanding & Problem Formulation | 10% | Fully |
| Modality-Specific Preprocessing & Representation | 16.67% | Fully |
| Unimodal Baselines | 13.33% | Fully |
| Comparative Evaluation & Complexity | 13.33% | Contributes (medium) |
| Reproducibility, Implementation Quality & Demonstration | 6.67% | Shared |
About 40% of the marks depend directly on Phase 1.

---

## 2. Hard environment constraints (verified)

- The sandbox's network allows only: `api.anthropic.com, api.github.com, archive.ubuntu.com, codeload.github.com, conda.anaconda.org, crates.io, files.pythonhosted.org, github.com, index.crates.io, npmjs.com, npmjs.org, pypi.org, pythonhosted.org, raw.githubusercontent.com, release-assets.githubusercontent.com, security.ubuntu.com, static.crates.io, www.npmjs.com, www.npmjs.org, registry.npmjs.org, registry.yarnpkg.com, yarnpkg.com`.
- **Tested: `huggingface.co` does not resolve** from the sandbox. So the sandbox cannot download CrisisMMD from Hugging Face, cannot download pretrained weights (mpnet, CLIP, ResNet), and has no GPU.
- **Claude cannot run Google Colab.** It can only write the notebook; the user runs it once.
- The sandbox filesystem resets between tasks. **Anything not pushed to GitHub is lost.**
- pip needs `--break-system-packages`. Working dir `/home/claude`; clone the repo there.
- Consequence (decision **D13**): write and smoke-test all code here on **synthetic mini-data** (fake IDs, random embeddings, tiny text strings), then have the user run one Colab "run all" notebook that downloads data, extracts features and pushes them to the repo. Everything downstream of the features (validation, baselines, evaluation, tables) is then run in the sandbox from the pushed files.
- A reachable route for real data inside the sandbox: if the user uploads the small annotation JSON/TSV files to chat, or commits them to `data/annotations/`, the audit and TF-IDF baseline can run in the sandbox on real data (images and neural embeddings still need Colab).

---

## 3. Standing instructions from the user (obey throughout)

- Do most of the work. The user only runs the final Colab notebook at the end.
- **Do not ask project questions.** Decide everything yourself, aligned with maximising marks.
- **Always go above and beyond**, but the base handout requirements must be fully met first.
- **Push to GitHub as you work** so no work is lost, and keep handoff files current so Person 2's Claude has a complete handover.
- State **exactly what decisions were made and what was done** (`DECISIONS.md`, `HANDOFF.md`).
- Tell the user the **effort level** used for each chunk (section 8 gives it; repeat it in the chunk's chat summary).
- Reconfirm the plan against the handout before presenting results; make sure everything is complete before claiming a chunk is done.
- The user must be able to defend everything: produce `DEFENSE_QA.md`.

---

## 4. Locked decision log (copy these into `DECISIONS.md` in Chunk 0)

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
| D13 | Build on synthetic data here; real extraction in one Colab notebook run by the user; Colab commits features to GitHub. | Network constraints (section 2). |
| D14 | Class imbalance handled by **class weights**, no oversampling in baselines. | Keeps baselines simple and comparable. |
| D15 | Features are extracted for the **union of pairs across humanitarian and informative configs**, in one master table, so both tasks and Person 2 share one feature store. Label files are separate per task and split and reference `pair_key`. | Avoids duplicate extraction; guarantees alignment. |
| D16 | Cleaning text for neural embedding is **light** (strip URLs, @mentions, RT marker, normalise whitespace, keep hashtag words by dropping the `#`, keep emoji as-is or convert via `emoji.demojize` — choose by checking encoder behaviour, log choice). TF-IDF uses stronger normalisation (lowercase, stopwords kept off by default, tokenizer on word characters). Both documented side by side. | Embedders work best on natural text; TF-IDF needs normalisation. |
| D17 | Add **per-event macro-F1** breakdown and error analysis (top confusions, saved misclassified examples) as extras. | Above-and-beyond for the interpretation criteria. |

### Facts about the dataset already verified (from the Hugging Face page)
- Configs: `humanitarian`, `informative`, `damage` (damage is **not** used; it is image-only severity and out of scope, mention in problem formulation).
- Each config has `train.json`, `dev.json`, `test.json`. `humanitarian` train has **13,608** examples; dev/test counts not yet seen.
- `informative` files: train ~5.5 MB, dev ~0.9 MB, test ~0.9 MB.
- Humanitarian label names seen: `not_humanitarian`, `other_relevant_information`, `rescue_volunteering_or_donation_effort`, `vehicle_damage` (indices 4-7). Remaining four are expected to be `affected_individuals`, `infrastructure_and_utility_damage`, `injured_or_dead_people`, `missing_or_found_people` (indices 0-3, **verify from the real files**).
- Records contain: event name, tweet id, image id, tweet text, image path of the form `data_image/<event>/<d_m_yyyy>/<tweet_id>_<n>.jpg`, and the label.
- Events: california_wildfires, hurricane_harvey, hurricane_irma, hurricane_maria, iraq_iran_earthquake, mexico_earthquake, srilanka_floods.
- Images are stored inside the HF repo under `data_image/`. A parquet-converted branch exists at `refs/convert/parquet`.
- Version 2.0 removed the "Don't know or can't judge" label.
- Loading: `load_dataset("QCRI/CrisisMMD", "humanitarian")` (and `"informative"`) is the documented route. **Not yet verified:** whether images come back decoded or only as path strings; the loader must handle both and fall back to `huggingface_hub.snapshot_download` with `allow_patterns` for the images.
- **Not verified, check in Chunk 2:** the ~16,000 tweets / ~18,000 images figure the user quoted; how many pairs appear in both configs; whether any pair is in different splits across the two configs.

---

## 5. Repository layout (create in Chunk 0)

```
README.md  HANDOFF_PLAN.md  PROGRESS.md  DECISIONS.md  HANDOFF.md  CHANGELOG.md
COMPLIANCE_CHECK.md  DEFENSE_QA.md  PERSON2_START_HERE.md
requirements.txt  Makefile  .gitignore  LICENSE_NOTE.md
configs/config.yaml
docs/01_problem_formulation.md ... 07_baseline_evaluation.md
src/crisismmd/{config,data,text_clean,text_features,image_features,validate,models,evaluate,timing,utils}.py
scripts/{download_data,build_master_table,extract_features,validate_features,run_baselines,make_tables,smoke_test}.py
notebooks/{00_problem_and_audit,01_text_preprocessing,02_image_preprocessing,03_feature_validation,04_unimodal_baselines}.ipynb
notebooks/colab_run_all.ipynb
data/annotations/      # small JSON/TSV files only
data/processed/        # master table, label tables (CSV/parquet, small)
features/              # .npy + index.csv + manifest.json
results/{tables,figures,predictions,probabilities,models,logs}/
tests/
```
`.gitignore`: raw images, `data_image/`, `*.jpg`, `*.png` outside `results/figures`, `__pycache__`, `.ipynb_checkpoints`, `.env`, `*token*`, `.git-credentials`, model weights.

---

## 6. Feature and handover contract (what Person 2 receives)

- `features/index.csv`: one row per kept pair, columns `row, pair_key, tweet_id, image_id, event, image_ok`. **Row order defines every feature matrix's row order.**
- Feature files, all with the same row order as `index.csv`:
  - `features/text_mpnet_768.npy`, `features/image_clip_512.npy` (primary)
  - `features/text_tfidf.npz` (sparse) + vocabulary file, `features/image_resnet50_2048.npy` (ablation)
- Label tables `data/processed/labels_{task}_{split}.csv` with `pair_key, label, label_name, row`, where `row` points into `index.csv`. Tasks: `humanitarian`, `informative`.
- Saved predictions and probabilities: `results/probabilities/{model_id}_{train_oof|dev|test}.npy` with class order recorded in `results/probabilities/classes.json`; `results/predictions/*.csv`.
- `results/tables/baseline_table.csv` with columns: `config, task, modality, extractor, classifier, feature_dim, macro_f1, macro_f1_ci_low, macro_f1_ci_high, accuracy, weighted_f1, fit_time_s, predict_time_s, extraction_time_s, extraction_time_per_sample_ms, cpu_extraction_ms_per_sample, n_train, n_dev, n_test, hyperparameters, seed`.
- This matches the handout's final table columns (Configuration, Method, Evaluation Result(s), Feature Dimension, Execution Time); Person 2 appends fusion and missing-modality rows.
- `HANDOFF.md` records exact rules: split names, label list and order, class weights used, scaler (train-fit only), seeds.

---

## 7. Git protocol (every chunk)

- `cd /home/claude/datamining` (re-clone `https://github.com/gul952/datamining.git` if the sandbox reset; `git pull` first).
- Commit and push after each substantive file; `git commit -m "chunkN: <what>"`, `git push origin main`; then `git tag chunkN-done` and `git push --tags` when the chunk finishes.
- After every push, verify with `git log --oneline -3` and `git ls-remote origin`. If a push fails, say so immediately and retry; never claim work is pushed when it is not.
- End of chunk: update `PROGRESS.md` (status table), `DECISIONS.md` (new decisions), `HANDOFF.md` (what exists, how to run, known issues), `CHANGELOG.md` (one dated entry).
- No secrets in any commit. Large files over 90 MB are split or excluded (D12).

---

## 8. The chunks (effort level in brackets is what to report to the user)

### Chunk 0 — Bootstrap  [effort: Low]
- Create the layout (section 5), `.gitignore`, `requirements.txt` (pandas, numpy, scikit-learn, scipy, matplotlib, seaborn, pyyaml, pytest, tqdm, imagehash, pillow, datasets, huggingface_hub, sentence-transformers, open_clip_torch or `transformers`, torch, torchvision, emoji, jupyter, nbformat), `configs/config.yaml` (seed, paths, model names, grids), tracking files seeded from this plan, `LICENSE_NOTE.md` (CC BY-NC-SA 4.0 attribution and citation: Alam, Ofli, Imran, "CrisisMMD: Multimodal Twitter Datasets from Natural Disasters", ICWSM 2018).
- Install what is installable in the sandbox; note what is Colab-only.
- Done when: pushed, `PROGRESS.md` shows Chunk 0 DONE.

### Chunk 1 — Problem formulation (Task 1)  [effort: High]
- `docs/01_problem_formulation.md` covering: mining objective; why humanitarian classification; secondary objective; modalities and what each carries; target variable and the 8 classes with definitions; intended outcome (**disaster-response triage**: route tweets to the right responders, image may be costly or unavailable); success criteria (macro-F1 because of imbalance); evaluation design and why the same objective is kept across all configurations; scope (`damage` config excluded and why); assumptions and risks; ethical and licensing notes (non-commercial, sensitive content, anonymity, CC BY-NC-SA).
- Include a one-page "problem card" the user can read aloud in the demo.
- Done when: doc pushed and it explicitly answers each of: objective, modalities, target, outcome.

### Chunk 2 — Acquisition and dataset audit (Task 2)  [effort: High]
- `scripts/download_data.py`: pulls the three configs via `datasets.load_dataset`, handles decoded images or path strings, falls back to `snapshot_download`; writes annotation files into `data/annotations/`; prints column names; works with `--synthetic` for the sandbox.
- `scripts/build_master_table.py`: union of pairs across configs, `pair_key`, event, splits per task, image path, image-readable flag; writes `data/processed/*`.
- Audit notebook + `docs/02_dataset_audit.md` with tables and plots for **all** of: modality alignment (every tweet has image, every image maps to a tweet, one tweet with several images); missing values (empty text, null label, missing/corrupt/tiny images); class imbalance per split and per event with imbalance ratio; dimensionality (token length distribution, image width/height/aspect distribution, channels, raw dims vs feature dims); duplicates (exact text, normalised text after stripping RT/URLs/mentions, image MD5 and perceptual hash); **leakage** across splits (tweet id, normalised text, image hash) and across tasks; label consistency (same image or tweet with conflicting labels); label overlap between `humanitarian` and `informative`; retweet share; non-English or very short text; event/time distribution.
- For each issue found record: issue, count, severity, handling decision (log in `DECISIONS.md`).
- Run on synthetic data to test the code; run on real annotation files if available; **final real numbers come from the Colab run** (Colab runs this audit too and pushes the output tables).
- Done when: code tested, `docs/02_dataset_audit.md` has a complete template with the issues-and-handling table, real numbers filled in once available.

### Chunk 3 — Text preprocessing and features (Task 3)  [effort: High]
- `text_clean.py`: two documented pipelines (light for neural, stronger for TF-IDF; D16) with unit tests (URL, mention, RT, hashtag, emoji, empty-after-clean fallback to original text).
- `text_features.py`: mpnet embedding (batching, normalisation, device auto-detect, timing) and TF-IDF (fit on train only).
- Build TF-IDF features here if real annotation files are available (no internet to HF needed).
- `docs/03_text_preprocessing.md`: every step, parameter, and why; before/after examples.
- Done when: tests pass, features code tested on synthetic text, doc pushed.

### Chunk 4 — Image preprocessing, features and the Colab notebook (Task 4)  [effort: High]
- `image_features.py`: open, convert RGB, handle corrupt/missing files, CLIP preprocessing (resize/centre-crop/normalise as the model expects), ResNet-50 (ImageNet transforms), L2-normalisation, batch extraction, timing; GPU and CPU.
- `docs/04_image_preprocessing.md`.
- `notebooks/colab_run_all.ipynb` (**the single notebook the user runs**): installs requirements; clones the repo using a token from Colab Secrets (`userdata.get('GITHUB_TOKEN')`, never printed); downloads data; builds master table; runs the audit; extracts text and image features; times 200-sample CPU runs; runs feature validation; runs the baselines if time allows; writes manifests; commits and pushes features and results in parts under 90 MB; prints a clear summary and stops with a readable message on failure. Make cells idempotent so a rerun resumes.
- Done when: notebook is syntactically valid (`nbformat.validate`), every cell's code was unit-tested on synthetic data where possible, and the user instructions at the top say exactly: set Colab Secret `GITHUB_TOKEN`, select GPU runtime, Runtime → Run all.

### Chunk 5 — Feature validation (Task 5)  [effort: High]
- `validate.py` + `scripts/validate_features.py` assertions: matching row counts and IDs across modalities; same row order as `index.csv`; no NaN or inf; no all-zero rows; L2 norms ≈ 1 for normalised features; dims 768 / 512 / 2048; per-dimension variance summary; label coverage per split; no `pair_key` in more than one split within a task; duplicate-embedding check.
- Sanity visualisations: PCA 2-D and t-SNE (subsample) coloured by class for each modality; nearest-neighbour class purity; class-centroid separability; cross-modal agreement check.
- `docs/05_feature_validation.md`, plus a pass/fail table written to `results/tables/feature_validation.csv`.
- Done when: suite passes on synthetic data, and on real features once available.

### Chunk 6 — Unimodal baselines (Task 6)  [effort: Max]
- `models.py`: LR and MLP wrappers with identical interfaces; dev-grid for C and for MLP width/dropout/learning rate; class weights; seeds; 5-fold out-of-fold train probabilities; save fitted models.
- `scripts/run_baselines.py`: for each task (humanitarian, informative), modality (text, image), extractor (primary and ablation), classifier — same splits, same preprocessing rules, same seeds. Never touch test during tuning (D09).
- Done when: runs end-to-end on synthetic and on any real features available; outputs match the contract in section 6.

### Chunk 7 — Baseline evaluation (Task 7)  [effort: High]
- `evaluate.py`: all D08 metrics, bootstrap CIs, per-class report, confusion matrices (counts and normalised), per-event macro-F1, top-confusion error analysis with saved example rows, learning-curve style plot (train size vs dev macro-F1) as an extra.
- `timing.py` + results: extraction, fit, predict, CPU-per-sample timings, feature dimensions, hyperparameters.
- `results/tables/baseline_table.csv` and `docs/07_baseline_evaluation.md` with the **"Modality 1 only"** and **"Modality 2 only"** rows ready for the handout's final comparison table; accuracy-versus-dimension and accuracy-versus-time plots.
- Done when: table complete with real numbers (after the Colab run) and every column populated.

### Chunk 8 — Secondary objective and extras  [effort: Medium-High]
- Informative vs not informative, same pipeline; ablation extractors; dedup-sensitivity evaluation; optional merged-class view; calibration (ECE) if cheap.
- Done when: extra tables pushed with a short comparison paragraph.

### Chunk 9 — Reproducibility pass  [effort: Medium]
- `README.md` Phase 1 section: data source link and how to obtain it, environment setup, run order (1 download → 2 master table → 3 audit → 4 text features → 5 image features → 6 validation → 7 baselines → 8 tables), expected outputs and runtimes, seed policy, licence note, citation. `Makefile` targets. `scripts/smoke_test.py` runs everything on synthetic data in under a few minutes. Test in a fresh clone.
- Done when: fresh clone + smoke test passes.

### Chunk 10 — Handover package  [effort: High]
- `HANDOFF.md` final, `PERSON2_START_HERE.md` (a paste-ready prompt for Person 2's Claude: repo URL, what exists, feature contract, decisions, what Person 2 must do, what not to redo, known issues), `handoff_manifest.json` (file list, hashes, shapes), `DEFENSE_QA.md` (30+ likely questions with answers: why these encoders, why macro-F1, why official splits, leakage, imbalance handling, timing method, why CPU timing, what could be wrong, how fusion will compare, etc.).
- Done when: everything in the Task Distribution handover list is checked off in `HANDOFF.md`.

### Chunk 11 — Final compliance audit  [effort: Max]
- `COMPLIANCE_CHECK.md`: row by row against the compliance chart (section 9); evidence path for each; mark any gap and fix it. Re-run the smoke test and validation. Tag `phase1-handover`.
- Done when: every row is satisfied or has an explicit documented exception.

**Dependencies:** Chunks 0-5 and the code of 6-8 can be built here with synthetic data. Real numbers need the user's Colab run after Chunk 4; Chunks 5-8 are then re-run on real features and their docs filled in.

---

## 9. Compliance matrix (handout wording → where it is covered)

| Requirement (handout / task distribution) | Covered in |
|---|---|
| "Define the data-mining problem and audit the dataset, including modality alignment, target or mining objective, dimensionality, missing values, imbalance, and major data-quality issues" | Chunks 1, 2 |
| "Preprocess each modality independently and convert it into a suitable numerical feature representation" | Chunks 3, 4 |
| "Develop unimodal baselines by applying the same primary mining objective separately to each modality" | Chunk 6 |
| "Compare the main configurations using suitable evaluation measures together with feature dimensionality and execution time" (Person 1 rows) | Chunk 7 |
| "The same primary objective must be maintained across the unimodal and multimodal experiments" | D01, D07, section 6 |
| "Dataset must be publicly accessible" / dataset source and instructions | Chunk 9 (README) |
| "Selected dataset must be approved by the instructor before implementation begins" | Section 12 (user action) |
| "Complete executable code, notebook, workflow, or project files" | Chunks 4, 9 |
| "A short README containing environment/setup instructions and the order in which files should be executed" | Chunk 9 |
| "Modality 1 only" / "Modality 2 only" rows of the final table (Method, Evaluation Result(s), Feature Dimension, Execution Time) | Chunk 7 |
| TD handover: cleaned data; numerical features; documented preprocessing; two unimodal baselines; metrics and dimensions; reproducible workflow | Chunks 3-10 |
| TD: Task 5 "Verify feature quality, dimensions, alignment, and compatibility with the mining objective" | Chunk 5 |
| TD: Task 7 "Record evaluation metrics, feature dimensions, execution time, and model configurations" | Chunk 7 |

---

## 10. Risks and fallbacks

| Risk | Fallback |
|---|---|
| HF `load_dataset` returns images differently than expected | Loader handles decoded and path forms; fallback `snapshot_download(allow_patterns=...)`; parquet branch as a last resort |
| Colab runtime limit hit during extraction | Cells idempotent, checkpoint per split to disk and to GitHub; reduce batch size; resume |
| Feature file over 90 MB | float16 and/or split parts, listed in manifest |
| Config label names differ from expectation | Read real label names from the files; log new decision |
| Pairs differ between `humanitarian` and `informative` | Union table (D15); report overlap |
| Token problems | Ask the user for a new fine-grained token with Contents: read/write on `gul952/datamining`, short expiry |
| Sandbox reset | Re-clone and `git pull`; all state lives in the repo |
| Real data unavailable in sandbox | Everything validated on synthetic data; numbers filled after Colab |

---

## 11. Definition of done for Phase 1

Every chunk DONE; smoke test passes in a fresh clone; real-data features and baseline table pushed; validation passes on real features; `HANDOFF.md`, `PERSON2_START_HERE.md`, `DEFENSE_QA.md`, `COMPLIANCE_CHECK.md` complete; tag `phase1-handover` pushed.

---

## 12. Things only the user can do

1. Get **Dr. Rabia Irfan's approval for CrisisMMD** before implementation (it is not in the suggested pool).
2. Provide a **fresh GitHub token** if the sandbox no longer has one, and **revoke** the token pasted earlier in chat.
3. After Chunk 4: open `notebooks/colab_run_all.ipynb` in Colab, add Secret `GITHUB_TOKEN`, choose a GPU runtime, **Runtime → Run all** (about 30-60 minutes).
4. Optionally upload the annotation JSON files to chat so the audit and TF-IDF baseline can be run on real data here.
5. Read `DECISIONS.md` and `DEFENSE_QA.md` before the demo; send `PERSON2_START_HERE.md` to Person 2.

---

## 13. Paste-ready prompt for a fresh Claude (Person 1 continuation)

> You are continuing Person 1's work on the DS311 CrisisMMD project. Clone `https://github.com/gul952/datamining.git` (I will give you a GitHub token; never write it into any file). Read `HANDOFF_PLAN.md` fully, then `PROGRESS.md`, then continue from the first chunk not marked DONE. Do not ask me project questions; decide to maximise the rubric and log decisions in `DECISIONS.md`. Push to GitHub after every substantive file and update the tracking files at the end of every chunk. Tell me the effort level for each chunk. Remember: the sandbox cannot reach huggingface.co and you cannot run Colab, so build and test on synthetic data and prepare the Colab notebook for me to run.

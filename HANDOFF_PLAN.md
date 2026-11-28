# HANDOFF_PLAN.md — Person 1 (Phase 1) master plan

> **Read this whole file first.** It is written so a fresh Claude session can continue Person 1's work with no other context. Check `PROGRESS.md` for the current state, then continue from the first chunk that is not marked DONE.

Last updated: 2026-11-28 · Status: **Chunks 0 and 1, checkpoints 2A–2F, 3A–3C, 4A–4F, 5A–5C and 6A–6E, 7A–7C, 8A–8B, 9A–9C and 10A–10C and 11A–11B implemented and CI-validated at code level; real-data execution remains pending Colab. Real Colab runs for 4E/4F remain pending.** Check `PROGRESS.md` for the verified current state.

---

## 0. How to use this file (instructions to the next Claude)

1. Read sections 1-4 (context, constraints, standing instructions, decisions), then use the lettered checkpoints in section 8 in order during the active continuation.
2. Open `PROGRESS.md`. Continue at the first checkpoint not marked DONE. During an active user-authorised continuation, proceed through successive checkpoints in order; keep every checkpoint's acceptance gate independent.
3. Push and verify after every checkpoint using the branch protocol in section 7; once a gate passes, proceed to the next checkpoint without waiting for a new user prompt during the active session.
4. Update `PROGRESS.md`, `DECISIONS.md`, `HANDOFF.md`, `CHANGELOG.md` at the end of every chunk.
5. **Do not ask the user project questions.** Make the decision that maximises the rubric, log it in `DECISIONS.md` with the reason, and continue. Only ask the user for things only they can do (section 12).
6. If a plan assumption turns out false against the real data, adapt, log a new decision `D1x`, and carry on.
7. Direct repository edits use the connected GitHub App on `main`; do not ask the user for a token for ordinary ChatGPT-side commits. The Colab notebook may require a separate token stored only in Colab Secrets for Colab-side pushes. Never request that token in chat, print it, or write it into any file, commit, notebook output, or log.

---

## 1. Project context

- Course: **DS311 Data Mining (2+1), NUST SEECS, BSDS-02 Fall 2026**, instructor **Dr. Rabia Irfan**. Lab Project / Complex Engineering Activity (CEA), 30 marks, CLO 4. Announced Week 5, due Week 16.
- Central question: **does combining modalities give a meaningful advantage over each modality alone**, and is the extra complexity justified?
- Dataset: **CrisisMMD v2.0** (Alam et al., ICWSM 2018), multimodal Twitter data from natural disasters (tweet text + attached image per tweet-image pair), CC BY-NC-SA 4.0.
  - Source: https://crisisnlp.qcri.org/crisismmd · Hugging Face mirror: `QCRI/CrisisMMD`
  - Not in the handout's suggested pool; the user **confirmed instructor approval was obtained on 2026-11-27** (section 12).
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

## 7. Git protocol (every checkpoint)

- Branch history: the planning-only branch `planning/fine-grained-workplan` and the implementation branch `phase1/person1-work` were both merged (fast-forward, no conflicts) into **`main`** on 2026-11-28 after an independent verification. `main` is now the single integrated branch (the two old branches have been deleted) and the Colab notebooks clone it. Push further work to `main` (or to a short-lived branch merged straight back); do not recreate parallel long-lived branches. The handover tag is still withheld until the real Colab gates pass.
- Before each checkpoint: fetch/pull the latest branch state, inspect the relevant files, and confirm assumptions against the actual repository. Never blindly overwrite files.
- Keep each checkpoint focused. Prefer one cohesive commit per checkpoint; if GitHub's file API requires multiple commits, keep them sequential and clearly named. Never update the same path concurrently.
- After each checkpoint: run the stated tests, inspect changed files/diffs, update `PROGRESS.md`, `DECISIONS.md` (only when a new decision is made), `HANDOFF.md`, and `CHANGELOG.md`; commit and push the completed work to the working branch.
- Verify the pushed branch head and fetch the changed files again. State the exact branch, commit SHA, tests run, and any tests not run. Never claim a push or test succeeded without verifying it.
- Do not mark a checkpoint DONE if its acceptance checks fail. Record the failure, fix it within that checkpoint, or split the issue into a new explicitly named checkpoint.
- A checkpoint tag is optional; preserve existing `chunk0-done` and `chunk1-done` tags. Use the final `phase1-handover` tag only after the final compliance checkpoint passes.
- No secrets in any commit. The GitHub App connection is used for repository edits from ChatGPT; the Colab notebook may still need a user-provided GitHub token stored only in Colab Secrets for Colab-side pushes.
- Never commit raw images, pretrained weights, secrets, or generated files that exceed the 90 MB safe file target. Follow D12 for feature storage.
- Quality rule: synthetic-data success proves code-path behaviour only. It must never be presented as a real-data result. Clearly label pending real-data checks and require the Colab run before claiming real-data completion.


## 8. The work plan, split into small continuation checkpoints

**How to continue:** Use branch `main`. Each lettered checkpoint below is one focused unit of work. The user can simply prompt: **"Continue with checkpoint 2A only."** Finish that checkpoint, test it, push it, update the tracking files, then stop and report what is ready for the next prompt. Do not silently combine multiple checkpoints to save turns. If a checkpoint proves larger than expected, split it again (for example, 2A.1 / 2A.2) before compromising review or test quality.

**Checkpoint completion gate (applies to every checkpoint):**
1. Inspect the current repository and relevant existing code before editing.
2. Implement only the checkpoint's stated scope; keep interfaces compatible with the feature/handover contract in section 6.
3. Add or update focused tests, fixtures, or validation examples for the changed behaviour.
4. Run the relevant tests and report the exact command and outcome. Do not claim unrun tests passed.
5. Review the diff for accidental changes, leakage, secret exposure, label/split alignment, and reproducibility concerns relevant to the checkpoint.
6. Update progress and handoff notes, push the branch, verify the pushed commit, and report branch + commit SHA.
7. After the checkpoint passes, immediately continue with the next checkpoint in section 8 during the active session. Stop only for a genuine blocker or when the active session ends.

### Already completed

- **0 — Bootstrap** [effort: Low] — DONE. Existing project skeleton and tracking files. Preserve and inspect; do not redo without evidence.
- **1 — Problem formulation** [effort: High] — DONE. Existing problem formulation document. Real class counts remain pending the real-data audit.
- **2A — Repository reconnaissance and data-contract lock** [effort: Low] — DONE. See `docs/02_data_contract.md`; official schema, split metadata, label ordering, image decode behaviour and code gaps were documented. Actual loader/runtime checks remain for 2B.
- **2B — Robust dataset acquisition** [effort: Medium-High] — DONE (2026-11-28). See `src/crisismmd/data.py`, `scripts/download_data.py`, `tests/test_data.py`, and `docs/02_data_acquisition.md`. GitHub Actions passed compilation, **20 unit tests**, and the synthetic CLI smoke test. Real dataset download remains unverified until the Colab workflow is run.

### Chunk 2 — Acquisition and dataset audit (Task 2) [overall effort: High]

- **2A — Repository reconnaissance and data-contract lock** [Low]
  - Inspect the existing source skeleton, tests, configuration, notebooks, and docs; identify placeholders versus implemented code.
  - Verify the CrisisMMD v2.0 loader fields and image representation from the dataset's official metadata/documentation where reachable. Design a small explicit annotation schema and document unresolved format assumptions.
  - Acceptance: a concise data contract and repo gap list are documented; no existing working files are overwritten; tests for any schema helpers pass.
- **2B — Robust dataset acquisition** [Medium-High]
  - Implement the loader for the `humanitarian` and `informative` configs; handle decoded images and path-only records; use bounded retries, clear errors, and deterministic output.
  - Keep downloads out of Git; support a synthetic mode for local smoke tests and a real-data mode for Colab.
  - Acceptance: synthetic download path passes tests; loader validates required columns and emits an actionable message when network/data access fails.
- **2C — Pair key, master table, and label tables** [High]
  - Implement stable pair identity; union pairs across tasks; keep split membership and task labels separate; detect conflicting split membership rather than silently choosing one.
  - Acceptance: tests cover repeated tweet IDs with multiple images, overlap across tasks, absent task labels, duplicate rows, cross-task and within-task split conflicts, metadata/label conflicts, key collisions, and deterministic ordering. **DONE (2026-11-28):** `src/crisismmd/data.py`, `scripts/build_master_table.py`, `tests/test_master_table.py`, and `docs/02_pair_tables.md`; CI run `46057236586` passed with 34 tests.
- **2D — Core dataset audit** [Medium-High]
  - Audit modality alignment, missing/empty values, corrupt or unreadable images, tiny images, class counts and imbalance by split/event, event/time distribution, text lengths, and image dimensions.
  - Acceptance: tables are produced from synthetic fixtures; denominators are explicit; missingness is not hidden by filtering. **DONE (2026-11-28):** Added `src/crisismmd/audit.py`, `scripts/audit_dataset.py`, `tests/test_dataset_audit.py`, and `docs/02_core_dataset_audit.md`. Audit outputs retain every pair, include split/event/task denominators and hashes, check table alignment, and report temporal metadata as unavailable because the 2C schema has no timestamp. Tiny-image threshold is 32 px by default (configurable; D28). Synthetic tests cover valid/tiny/corrupt/missing/pathless images, empty/whitespace text, class zero-counts, event shares, alignment warnings, unsafe paths and CLI/overwrite behaviour. Real CrisisMMD counts remain pending Colab.
- **2E — Duplicate, leakage, and label-consistency audit** [High]
  - Check tweet IDs, exact/normalised text, image MD5 and perceptual hashes, split leakage, cross-task overlap, duplicate/conflicting labels, retweets, very short/non-English text where feasible.
  - Acceptance: fixtures deliberately containing each issue trigger the expected audit finding; no row is silently removed by the audit.
- **2F — Audit report and notebook integration** [Medium-High]
  - Complete `docs/02_dataset_audit.md`, an audit notebook, machine-readable audit outputs, and an issue/severity/handling table. Clearly distinguish synthetic results from real counts.
  - Acceptance: notebook validates, report covers every item in Chunk 2, and real-data fields remain explicitly pending until the real dataset is run. **DONE (2026-11-28):** consolidated report, integrated `notebooks/02_dataset_audit.ipynb`, and `tests/test_audit_notebook.py`. Notebook executes the 2D and 2E audit functions using existing 2C tables, surfaces provenance and compact findings without displaying raw tweet text; all output row-filter counters are asserted zero. GitHub Actions run [46060272485](https://github.com/gul952/datamining/actions/runs/46060272485) passed compilation, **48 tests**, notebook synthetic-fixture execution and the synthetic acquisition smoke test. Real findings remain pending the real-data Colab run.

### Chunk 3 — Text preprocessing and features (Task 3) [overall effort: High]

- **3A — Text-cleaning contract and unit tests** [Medium]
  - Implement light neural-text cleaning and stronger TF-IDF normalisation from D16; cover URLs, mentions, RT marker, hashtags, emoji, whitespace, null/empty text, and clean-to-empty fallback.
  - Acceptance: deterministic unit tests cover normal and edge cases; examples are documented.
- **3B — MPNet embedding extractor** [High]
  - Implement batched `all-mpnet-base-v2` extraction, device detection, float dtype, L2 normalisation, safe handling of empty text, checkpointing, and timing.
  - Acceptance: mocked/small synthetic tests verify output shape, finite values, norms, batching, and failure messages. Real model download/inference is a separate Colab gate.
- **3C — Train-only TF-IDF extractor and text documentation** [Medium-High]
  - Fit word 1–2 gram TF-IDF on train only, persist vocabulary/vectoriser metadata, transform dev/test without refitting, and document the leakage-safe fit boundary.
  - Acceptance: tests prove dev/test vocabulary cannot alter the fitted vocabulary; sparse outputs and row ordering match the contract.

### Chunk 4 — Image preprocessing, features, and Colab workflow (Task 4) [overall effort: High]

- **4A — Image path resolution and image-quality handling** [Medium] — DONE (2026-11-28). `preprocess_image` and `ImagePreprocessResult` in `src/crisismmd/image_features.py` resolve dataset/HF/PIL/byte sources safely, reject traversal and symlink escapes, apply EXIF orientation, convert to detached RGB with white alpha compositing, and report missing/unsafe/corrupt/tiny states without filtering. Tests cover the source and image-mode edge cases. CI run [46062395898](https://github.com/gul952/datamining/actions/runs/46062395898) passed compileall, 148 tests and the synthetic acquisition smoke test.
- **4B — CLIP image feature extractor** [High] — DONE (2026-11-28). `extract_clip_embeddings` uses OpenCLIP ViT-B/32 with OpenAI pretrained QuickGELU weights, device selection, eval/inference mode, the paired image transform, 512-d float32 L2-normalised output, and row-aligned zero/status records for invalid inputs. D30 pins architecture/checkpoint compatibility. CI run [46062878754](https://github.com/gul952/datamining/actions/runs/46062878754) passed compileall, 174 tests and synthetic acquisition smoke test. Real inference remains Colab-only.
- **4C — ResNet-50 ablation extractor** [Medium-High] — DONE (2026-11-28). `extract_resnet50_embeddings` uses Torchvision `ResNet50_Weights.IMAGENET1K_V2` and its matching transform; replaces the classifier with Identity for 2048-d pooled output; runs eval/inference mode and L2-normalises float32 features. D31 pins the weight choice. Mock tests verify loader, output, row alignment and error behaviour. CI run [46063192900](https://github.com/gul952/datamining/actions/runs/46063192900) passed compileall, 198 tests and synthetic acquisition smoke test. Real inference remains Colab-only.
- **4D — Extraction manifests, checkpoints, and file-size-safe persistence** [High] — DONE (2026-11-28). `src/crisismmd/feature_store.py` supports dense `.npy` and sparse CSR `.npz`, exact ordered/unique pair-ID JSONL indexes, per-split manifests, matrix/row-index/part SHA-256 hashes, shapes/dtypes/extractor metadata, atomic writes, resumable verified parts, and the 90 MiB per-part cap. `tests/test_feature_store.py` verifies round-trips, forced splitting, interrupted resume/repair, incompatible-run protection, and tamper detection. CI run [46063748572](https://github.com/gul952/datamining/actions/runs/46063748572) passed compileall, 221 tests and synthetic acquisition smoke test. Real feature files await Colab.
- **4E — Colab notebook: download and audit stages** [High] — DONE (notebook implementation and static validation; real Colab acquisition/audit still pending). Added `notebooks/04_colab_download_audit.ipynb`: real full-split CrisisMMD download, Drive persistence, 2C tables, 2D/2E audits, source/output hash checks for safe reruns, and provenance/zero-filter assertions. Acquisition manifest now records each annotation filename, SHA-256 and size. `tests/test_colab_notebooks.py` compiles all cells and tests the real-data gates and secret/raw-text policy; `tests/test_data.py` verifies acquisition hashes. See `docs/04_colab_run_guide.md`. CI run [46065077188](https://github.com/gul952/datamining/actions/runs/46065077188) passed compileall and 228 tests across source and notebook checks. Real 4E download and audits remain a required Colab gate.
- **4F — Colab notebook: feature extraction, validation, and push stages** [High] — DONE (notebook implementation and static validation; real inference/push pending). Added `notebooks/04_colab_feature_extraction.ipynb` for train-only TF-IDF, MPNet, CLIP and ResNet features on the same ordered `pair_key` split populations; Drive-backed output/checkpoints; file-size-safe feature persistence; row/dimension/finiteness/L2 validation; up-to-200-row CPU timing; and optional Contents-scoped GitHub push that stages only `features/`. It never stages raw data/images/model weights/secrets. Static tests validate notebook compilation, modality coverage, row-order validation, secret handling and exclusive staging. CI run [46064745567](https://github.com/gul952/datamining/actions/runs/46064745567) passed the combined static suite (228 tests). Real model downloads, extraction and optional push remain required Colab gates.

### Chunk 5 — Feature validation (Task 5) [overall effort: High]

- **5A — Structural and alignment validation** [Medium-High] — **DONE**. `src/crisismmd/validation.py` validates master uniqueness/splits, task label subsets and class mapping, hash-verified dense/sparse feature stores, exact pair-key order/count, dimensions, finite values, L2 norms, MPNet empty-text zero semantics, and image sidecar integrity/status semantics. CLI: `scripts/validate_features.py`; tests: `tests/test_feature_validation.py`; integration: `notebooks/04_colab_feature_extraction.ipynb`; documentation: `docs/05_feature_validation.md`. CI run [46066009425](https://github.com/gul952/datamining/actions/runs/46066009425) at `6a4b4220cafe693bc50191c201d684316ba251ec` passed compileall, **244 tests**, and synthetic acquisition smoke test. Real-data validation remains pending Colab.
- **5B — Numerical and representation diagnostics** [High] — **DONE**. `src/crisismmd/feature_diagnostics.py`, `scripts/diagnose_features.py`, and `tests/test_feature_diagnostics.py` add per-dimension variance, duplicate-row counts, labelled cosine nearest-neighbour purity, class-centroid separation, bounded PCA/TruncatedSVD and t-SNE, and cross-modal pairwise-similarity agreement. The API performs a 5A preflight and leaves source features unchanged. CI run [46068740748](https://github.com/gul952/datamining/actions/runs/46068740748) at `1a16471462a1178ef51d57405e642857db6755de` passed compileall, **251 tests**, and synthetic acquisition smoke test. Real data diagnostics remain pending Colab.
- **5C — Validation report and evidence outputs** [Medium] — **DONE**. `src/crisismmd/validation_report.py` and `scripts/build_feature_validation_report.py` consume the 5A alignment report and 5B diagnostic outputs; they produce `results/tables/feature_validation.csv`, `cross_modal_agreement.csv`, a SHA-256 manifest, variance/projection figures, and a run-specific Markdown report. The builder gates on 5A success/no filtered rows and 5B source non-mutation. Tests: `tests/test_validation_report.py`. CI run [46069071860](https://github.com/gul952/datamining/actions/runs/46069071860) at `767db02a36faf771c1f127ab5f276235f9b71947` passed compileall, **254 tests**, and synthetic acquisition smoke test. Real-data report remains pending Colab.

### Chunk 6 — Unimodal baselines (Task 6) [overall effort: Max]

- **6A — Shared experiment and split contract** [Medium-High] — **DONE**. `src/crisismmd/experiment.py` and `scripts/build_experiment_contract.py` fix the official class order, train-only balanced weights, official split exclusivity, feature-index-authoritative row alignment, seeds, scaling policy and model/probability names. D32 chooses no extra scaling by default, with optional train-fitted StandardScaler(with_mean=False). Tests: `tests/test_experiment_contract.py`. CI run [46069367480](https://github.com/gul952/datamining/actions/runs/46069367480) at `3081af0e15464806f846ebad93aa1fbe320e095c` passed compileall, **262 tests**, and synthetic acquisition smoke test.
- **6B — Logistic Regression baseline** [High] — **DONE**. `src/crisismmd/models.py` and `scripts/run_logistic_regression.py` implement dense/sparse Logistic Regression; C is selected on dev macro-F1 from train-fit candidates, with deterministic tie-break; the final estimator is refitted on train+dev using train-only weights, and test labels are not passed to the trainer (D33). Model and metadata persistence are covered in `tests/test_logistic_regression.py`. CI run [46069807377](https://github.com/gul952/datamining/actions/runs/46069807377) at `dac38d1126ddf8b3086b379ca6e9b8f6532af9ad` passed compileall, **268 tests**, and synthetic acquisition smoke test.
- **6C — MLP baseline** [High] — **DONE**. `src/crisismmd/models.py` implements a one-hidden-layer sklearn MLPClassifier using class-weighted `partial_fit` epochs, dev macro-F1 early stopping, a hidden-width/learning-rate grid selected by mean dev macro-F1 across seeds 42–46, and final seed-specific train+dev refits. CLI: `scripts/run_mlp.py`; tests: `tests/test_mlp.py`. D34 records the sklearn limitation that dropout is not implemented/applied. CI run [46070691227](https://github.com/gul952/datamining/actions/runs/46070691227) at `8d65076b0be3018390d507b9e16fad4c53db2a68` passed compileall, **276 tests**, and synthetic acquisition smoke test.
- **6D — Out-of-fold probabilities and model artefacts** [High]
  - Implement 5-fold train OOF probabilities without leaking each fold's held-out labels into its fit; save train OOF/dev/test probabilities and class metadata.
  - Acceptance: every probability matrix aligns to the expected IDs, rows sum to one within tolerance, and folds are disjoint.
- **6E — Baseline orchestration across tasks and modalities** [Max]
  - Run humanitarian and informative tasks across text/image, primary/ablation extractors, and the two classifier families through one stable CLI.
  - Acceptance: a synthetic end-to-end run covers all supported combinations and creates exactly the expected outputs; failures name the missing input clearly.

### Chunk 7 — Baseline evaluation and timing (Task 7) [overall effort: High]

- **7A — Core metrics and confidence intervals** [High] — **DONE**. `src/crisismmd/evaluation.py` and `scripts/evaluate_probabilities.py` compute fixed-class metrics, per-class tables, confusion matrices and seeded stratified percentile bootstrap 95% macro-F1 CIs; reports enforce exact pair-key alignment and persist JSON/CSV outputs. Tests: `tests/test_evaluation.py`. CI run [46130587712](https://github.com/gul952/datamining/actions/runs/46130587712) passed compileall, **291 tests**, and synthetic acquisition smoke test.
- **7B — Error analysis and per-event results** [Medium-High] — **DONE**. `src/crisismmd/error_analysis.py` and `scripts/analyze_errors.py` compute per-event macro-F1, top class confusions and misclassified-pair reports using safe identifiers only; reports join master event names by pair key and never export raw tweet/image data. Tests cover small event groups and absent classes. CI run [46130899924](https://github.com/gul952/datamining/actions/runs/46130899924) passed compileall, **295 tests**, and synthetic acquisition smoke test.
- **7C — Timing, tables, and interpretation** [High] — **DONE**. `src/crisismmd/comparison.py` and `scripts/build_baseline_table.py` combine 7A final test metrics, feature dimensions, model fit/predict timings, extractor timings, CPU encoder sample timings, hardware/batch settings and hyperparameters into the rubric-compatible baseline table plus per-task figures. Missing timings remain null. MLP final test prediction timings are now recorded per seed. CI run [46131150976](https://github.com/gul952/datamining/actions/runs/46131150976) passed compileall, **298 tests**, and synthetic acquisition smoke test.

### Chunk 8 — Secondary objective, ablations, and robustness [overall effort: Medium-High]

- **8A — Informative task and extractor ablation pass** [Medium-High] — **IMPLEMENTED / REAL RUN PENDING**. The default 6E suite covers both tasks × four features × two classifiers; `src/crisismmd/ablation.py` and `scripts/verify_ablation_coverage.py` verify class metadata, train OOF/dev/test probability dimensions, and pair-key order against the shared feature index. Tests: `tests/test_ablation.py`. CI run [46131431505](https://github.com/gul952/datamining/actions/runs/46131431505) passed compileall, **303 tests**, and synthetic acquisition smoke test. Run against real outputs after Colab.
- **8B — Dedup sensitivity and optional analyses** [Medium] — **IMPLEMENTED / REAL RUN PENDING**. `src/crisismmd/sensitivity.py` and `scripts/run_overlap_sensitivity.py` derive train-overlap test exclusions from 2E cross-split duplicate groups and compare full-test vs filtered-test metrics on the same saved probabilities. Outputs are explicitly sensitivity-only. Tests: `tests/test_sensitivity.py`. CI run [46131431505](https://github.com/gul952/datamining/actions/runs/46131431505) passed compileall, **303 tests**, and synthetic acquisition smoke test. Real overlap analysis waits on the actual 2E report and model probabilities.

### Chunk 9 — Reproducibility and usability [overall effort: Medium]

- **9A — README, setup, and data/licence instructions** [Medium] — **DONE**. `README.md` now covers environment, CrisisMMD scope, CC BY-NC-SA 4.0 obligations, exact Colab/local execution order, expected outputs, and synthetic-vs-real evidence boundaries. See `docs/09_reproducibility.md`.
- **9B — Makefile, CLI, and synthetic smoke test** [Medium] — **DONE**. Makefile targets now map to the actual pipeline CLIs; `make smoke` compiles and runs offline synthetic acquisition in a temporary directory. CI invokes this target. See `Makefile` and `docs/09_reproducibility.md`.
- **9C — Fresh-checkout reproducibility audit** [Medium] — **DONE**. `scripts/reproducibility_audit.py` checks required files, compiles source/scripts/tests, runs every supported CLI `--help`, and can assert a clean Git tree. CI run [46131826776](https://github.com/gul952/datamining/actions/runs/46131826776) passed compileall, **306 tests**, `make smoke`, and clean-checkout CLI audit.

### Chunk 10 — Handover package [overall effort: High]

- **10A — Person 2 feature and experiment contract** [Medium-High] — **DONE at code/contract level; real artifacts pending**. `docs/10_handoff_contract.md`, `PERSON2_START_HERE.md`, `src/crisismmd/handoff.py` and `scripts/verify_person2_contract.py` define and verify feature/label/probability alignment, class order and split rules. Synthetic tests load feature/probability artifacts and assert pair/class order. CI run [46132365812](https://github.com/gul952/datamining/actions/runs/46132365812) passed **310 tests**, compileall, smoke and checkout audit.
- **10B — Defence preparation** [High] — **DONE**. `DEFENSE_QA.md` contains 35 evidence-linked questions/answers across problem, dataset, preprocessing, models, leakage, evaluation, timing, limitations and handoff. It explicitly distinguishes synthetic CI from real empirical results.
- **10C — Person 2 start-here and handoff review** [Medium-High] — **DONE for source handoff; regenerate manifest after Colab**. `PERSON2_START_HERE.md` gives the complete file/class/pair/probability contract and stacking example. `handoff_manifest.json` inventories tracked files with Git blob hashes and marks all 12 real feature stores pending with expected dimensions (not observed shapes). `scripts/build_handoff_manifest.py` regenerates a SHA-256 inventory and records observed feature-store shapes when real outputs exist. `HANDOFF.md` carries the next steps. CI run [46132365812](https://github.com/gul952/datamining/actions/runs/46132365812) passed **310 tests**, compileall, smoke and checkout audit.

### Chunk 11 — Final compliance and release [overall effort: Max]

- **11A — Requirement-by-requirement compliance audit** [High] — **DONE at code level**. `COMPLIANCE_CHECK.md` maps each Person 1 requirement to evidence and explicitly marks Colab-only findings pending. `scripts/compliance_audit.py` checks 22 source/licence/defence/security/file-inventory requirements. Latest CI [46132773576](https://github.com/gul952/datamining/actions/runs/46132773576) passed **311 tests**, compileall, smoke, checkout audit and **22/22 compliance checks**.
- **11B — Final regression, branch verification, and handover tag** [Max] — **CODE-LEVEL REGRESSION DONE; RELEASE TAG BLOCKED ON REAL DATA**. Latest branch-head CI [46132773576](https://github.com/gul952/datamining/actions/runs/46132773576) passed **311 tests**, compileall, `make smoke`, clean-checkout CLI audit and 22/22 compliance checks. Branch head was verified on `phase1/person1-work` before it was merged into `main`; no raw image/weight/secret or oversized tracked files were found. The real Colab data/features/baseline/evaluation gates remain pending, so do **not** create `phase1-handover` until they pass and `handoff_manifest.json` is regenerated with observed shapes and SHA-256 hashes.

**Dependencies and real-data gate:** Most code can be tested with synthetic fixtures. Model downloads, real image reads, final audit counts, and final benchmark metrics require a successful Colab execution because this sandbox cannot access `huggingface.co` and has no GPU. A checkpoint depending on that run must remain marked **BLOCKED: user Colab run required** rather than being falsely marked DONE. After the user runs Colab and commits the outputs, resume with the real-data verification checkpoints identified in `PROGRESS.md`.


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

1. **Instructor approval for CrisisMMD was confirmed by the user on 2026-11-27.** No further approval action is pending; retain any written approval evidence with the project if the course requires it.
2. For direct repository edits, the connected GitHub App currently has push permission. The Colab notebook still needs a suitable token stored only in Colab Secrets if Colab is to push generated outputs. Never paste or commit tokens.
3. After Chunk 4: open `notebooks/colab_run_all.ipynb` in Colab, add Secret `GITHUB_TOKEN`, choose a GPU runtime, **Runtime → Run all** (about 30-60 minutes).
4. Optionally upload the annotation JSON files to chat so the audit and TF-IDF baseline can be run on real data here.
5. Read `DECISIONS.md` and `DEFENSE_QA.md` before the demo; send `PERSON2_START_HERE.md` to Person 2.

---

## 13. Paste-ready prompt for a fresh Claude (Person 1 continuation)

> You are continuing Person 1's work on the DS311 CrisisMMD project. Clone `https://github.com/gul952/datamining.git` (I will give you a GitHub token; never write it into any file). Read `HANDOFF_PLAN.md` fully, then `PROGRESS.md`, then continue from the first chunk not marked DONE. Do not ask me project questions; decide to maximise the rubric and log decisions in `DECISIONS.md`. Push to GitHub after every substantive file and update the tracking files at the end of every chunk. Tell me the effort level for each chunk. Remember: the sandbox cannot reach huggingface.co and you cannot run Colab, so build and test on synthetic data and prepare the Colab notebook for me to run.

# HANDOFF (for Person 2's Claude)

Status: **Phase 1 is in progress.** Chunks 0 and 1, checkpoints 2A–2F, 3A–3C, 4A–4F, 5A–5C and 6A–6D are implemented and CI-validated. Real-data execution of 4E/4F remains pending Colab. Remaining work is tracked in small checkpoints in `HANDOFF_PLAN.md` section 8 and `PROGRESS.md`.
The final feature and label contract is in `HANDOFF_PLAN.md` section 6. Do not assume the features or baseline artefacts have been produced yet.

## What exists now

- Repository scaffold and configuration; inspect the current tree before relying on any placeholder.
- Core data/audit, text/image extractors, feature storage, both Colab workflows (4E/4F), 5A structural validation, 5B numerical diagnostics, and 5C report generation are implemented and CI-validated. No claim is made that the real dataset or pretrained models have been run yet; the Colab acceptance gate is documented in `docs/04_colab_run_guide.md`.
- `docs/01_problem_formulation.md` is complete for the current stage, including a read-aloud problem card.
- `DECISIONS.md` records D01-D35.
- `requirements-core.txt` is intended for lightweight sandbox tests; neural feature extraction dependencies/model weights are Colab-only.
- `HANDOFF_PLAN.md` section 8 is the fine-grained checkpoint plan. The active-session workflow proceeds through successive checkpoints without a new user prompt between them; each checkpoint retains its own tests, review, documentation, push and remote-verification gate.

## Current working branch and next checkpoint

- Planning-only branch: `planning/fine-grained-workplan`.
- Integrated branch: `main`. The earlier `phase1/person1-work` and `planning/fine-grained-workplan` branches were merged into it on 2026-11-28 and then deleted; `main` is the only branch. All next checkpoints belong here.
- Instructor approval for CrisisMMD: **user confirmed obtained on 2026-11-27**.
- GitHub App connection: repository push permission was verified on 2026-11-27.
- Completed checkpoint: **2A — repository reconnaissance and data-contract lock**. See `docs/02_data_contract.md`.
- Completed checkpoint: **2B — robust dataset acquisition**. See `docs/02_data_acquisition.md`. Its CI workflow passed 20 tests.
- Completed checkpoint: **2C — pair keys, master table and task-label tables**. See `docs/02_pair_tables.md`. CI run [46057236586](https://github.com/gul952/datamining/actions/runs/46057236586) passed compilation, 34 tests, and the synthetic downloader smoke test.
- Completed checkpoint: **2D — core data-quality audit**. See `docs/02_core_dataset_audit.md`; implementation is in `src/crisismmd/audit.py` and `scripts/audit_dataset.py`, with synthetic tests in `tests/test_dataset_audit.py`.
  - CI run [46058481506](https://github.com/gul952/datamining/actions/runs/46058481506) passed compileall, **39 tests**, and the synthetic acquisition smoke test. The audit is code-verified on fixtures only; real CrisisMMD counts still require Colab.
- Implemented checkpoint: **2E — duplicate, leakage, and label-consistency audit**. See `docs/02_leakage_audit.md`; code in `src/crisismmd/leakage.py`, CLI `scripts/audit_leakage.py`, tests `tests/test_leakage_audit.py`. CI run [46059472979](https://github.com/gul952/datamining/actions/runs/46059472979) passed compileall, **45 tests**, and the synthetic acquisition smoke test.
- Completed checkpoint: **2F — audit report and notebook integration**. The consolidated report is `docs/02_dataset_audit.md`, the notebook is `notebooks/02_dataset_audit.ipynb`, and notebook/report validation plus synthetic integration is in `tests/test_audit_notebook.py`. CI run [46060272485](https://github.com/gul952/datamining/actions/runs/46060272485) passed compilation, **48 tests**, notebook integration and synthetic acquisition smoke test.
- Completed checkpoint: **3A — text-cleaning contract and unit tests**. See `src/crisismmd/text_clean.py`, `tests/test_text_clean.py` and `docs/03_text_preprocessing.md`. CI run [46060981557](https://github.com/gul952/datamining/actions/runs/46060981557) passed compileall, 71 tests, and the synthetic acquisition smoke test.
- Completed checkpoint: **3B — MPNet embedding extractor**. See `src/crisismmd/text_features.py` and `tests/test_text_features.py`; implementation includes batching, L2 normalisation, deterministic zero rows for empty text, timing metadata, and hash-verified partial/resumable checkpoints. CI run [46061512358](https://github.com/gul952/datamining/actions/runs/46061512358) passed compileall, 94 tests, and synthetic acquisition smoke test. Real model downloads/inference remain a Colab gate.
- Completed checkpoint: **3C — train-only TF-IDF extractor and text documentation**. See `fit_tfidf_features`, `transform_tfidf_features`, `load_tfidf_vectorizer` in `src/crisismmd/text_features.py`, tests in `tests/test_tfidf_features.py`, and the expanded `docs/03_text_preprocessing.md`. Train-only vocabulary/IDF fit, dev/test transforms, float32 CSR row alignment, persistence and integrity hashes are tested. CI run [46061859803](https://github.com/gul952/datamining/actions/runs/46061859803) passed compileall, 118 tests, and synthetic acquisition smoke test. Real-data TF-IDF outputs remain pending Colab.
- Completed checkpoint: **4A — image path resolution and image-quality handling**. See `ImagePreprocessResult`/`preprocess_image` in `src/crisismmd/image_features.py`, `tests/test_image_preprocessing.py`, and `docs/04_image_preprocessing.md`. It safely resolves paths/HF payloads, normalises decoded sources to detached RGB (white alpha composite; EXIF-aware), and reports missing/unsafe/corrupt/tiny states without filtering. CI run [46062395898](https://github.com/gul952/datamining/actions/runs/46062395898) passed compileall, 148 tests, and synthetic acquisition smoke test.
- Completed checkpoint: **4B — CLIP image feature extractor**. See `extract_clip_embeddings` in `src/crisismmd/image_features.py`, tests in `tests/test_clip_features.py`, and the updated `docs/04_image_preprocessing.md`. It implements batched 512-d float32 L2-normalised CLIP features, lazy device/model loading, row-aligned zero vectors/status records for invalid inputs, and valid-row indices for the shared D05 filter. D30 fixes OpenAI checkpoint/QuickGELU compatibility. CI run [46062878754](https://github.com/gul952/datamining/actions/runs/46062878754) passed compileall, 174 tests and synthetic acquisition smoke test. Real weights/inference remain a Colab gate.
- Completed checkpoint: **4C — ResNet-50 image ablation extractor**. See `extract_resnet50_embeddings` in `src/crisismmd/image_features.py`, tests in `tests/test_resnet_features.py`, and `docs/04_image_preprocessing.md`. It uses explicit Torchvision `IMAGENET1K_V2` weights, the associated inference transform, an Identity classification head, 2048-d float32 L2-normalised pooled features, and row-aligned status metadata. D31 records the reproducible weights/normalisation policy. CI run [46063192900](https://github.com/gul952/datamining/actions/runs/46063192900) passed compileall, 198 tests and synthetic acquisition smoke test. Real weights/inference remain a Colab gate.
- Completed checkpoint: **4D — extraction manifests, checkpoints and file-size-safe persistence**. See `src/crisismmd/feature_store.py`, `tests/test_feature_store.py` and `docs/04_feature_storage.md`. Dense NumPy and sparse CSR matrices are stored in ordered `pair_key` rows with SHA-256 manifest/index/part integrity, atomic resumable parts and a 90 MiB part limit. CI run [46063748572](https://github.com/gul952/datamining/actions/runs/46063748572) passed compileall, 221 tests and synthetic acquisition smoke test.
- Completed 4E notebook: `notebooks/04_colab_download_audit.ipynb`. It performs full official split/config download, table construction, 2D/2E audits, and hash-checked rerun reuse. Acquisition JSONL hashes/sizes are now included in the manifest. CI run [46065077188](https://github.com/gul952/datamining/actions/runs/46065077188) passed compileall and 228 tests. Real download/audit still needs a successful Colab run.
- Completed 4F notebook: `notebooks/04_colab_feature_extraction.ipynb`. It extracts MPNet/TF-IDF/CLIP/ResNet, stores Drive-backed pair-aligned features, validates outputs, times CPU sample, and optionally pushes only derived `features/` under a Colab Secret. CI run [46064745567](https://github.com/gul952/datamining/actions/runs/46064745567) passed 228 tests. Real inference and push are pending Colab.
- Run instructions and final acceptance checklist: `docs/04_colab_run_guide.md`.
- Completed checkpoint: **5A — structural and pair-alignment validation**. See `src/crisismmd/validation.py`, `scripts/validate_features.py`, `tests/test_feature_validation.py`, and `docs/05_feature_validation.md`. CI run [46066009425](https://github.com/gul952/datamining/actions/runs/46066009425) passed compileall, **244 tests**, and synthetic acquisition smoke test at commit `6a4b4220cafe693bc50191c201d684316ba251ec`. This is synthetic-only evidence; real feature validation still requires Colab.\n- Completed checkpoint: **5B — numerical and representation diagnostics**. See `src/crisismmd/feature_diagnostics.py`, `scripts/diagnose_features.py`, `tests/test_feature_diagnostics.py`, and `docs/05_feature_validation.md`. CI run [46068740748](https://github.com/gul952/datamining/actions/runs/46068740748) passed compileall, **251 tests**, and synthetic acquisition smoke test at commit `1a16471462a1178ef51d57405e642857db6755de`. Diagnostics are read-only and synthetic tests do not establish real-data results.
- Completed checkpoint: **5C — validation report and evidence outputs**. See `src/crisismmd/validation_report.py`, `scripts/build_feature_validation_report.py`, `tests/test_validation_report.py`, and `docs/05_feature_validation.md`. CI run [46069071860](https://github.com/gul952/datamining/actions/runs/46069071860) passed compileall, **254 tests**, and synthetic acquisition smoke test at commit `767db02a36faf771c1f127ab5f276235f9b71947`. The builder combines 5A/5B outputs and preserves explicit skipped/limitation statuses.
- Completed checkpoint: **6A — shared experiment and split contract**. See `src/crisismmd/experiment.py`, `scripts/build_experiment_contract.py`, `tests/test_experiment_contract.py`, and `docs/06_unimodal_baselines.md`. CI run [46069367480](https://github.com/gul952/datamining/actions/runs/46069367480) passed compileall, **262 tests**, and synthetic acquisition smoke test at commit `3081af0e15464806f846ebad93aa1fbe320e095c`.
- Completed checkpoint: **6B — Logistic Regression baseline**. See `src/crisismmd/models.py`, `scripts/run_logistic_regression.py`, `tests/test_logistic_regression.py`, and `docs/06_unimodal_baselines.md`. CI run [46069807377](https://github.com/gul952/datamining/actions/runs/46069807377) passed compileall, **268 tests**, and synthetic acquisition smoke test at commit `dac38d1126ddf8b3086b379ca6e9b8f6532af9ad`. D33 records dev-only C selection and final train+dev refit; test labels are not passed to the trainer.
- Completed checkpoint: **6C — MLP baseline**. See `src/crisismmd/models.py`, `scripts/run_mlp.py`, `tests/test_mlp.py`, `configs/config.yaml`, and `docs/06_unimodal_baselines.md`. CI run [46070691227](https://github.com/gul952/datamining/actions/runs/46070691227) passed compileall, **276 tests**, and synthetic acquisition smoke test at commit `8d65076b0be3018390d507b9e16fad4c53db2a68`. D34 records the sklearn backend and that dropout is not implemented/applied.
- Completed checkpoint: **6D — out-of-fold probabilities and model artefacts**. See `src/crisismmd/probabilities.py`, `scripts/run_oof_probabilities.py`, `tests/test_oof_probabilities.py`, and `docs/06_unimodal_baselines.md`. CI run [46071150134](https://github.com/gul952/datamining/actions/runs/46071150134) passed compileall, **281 tests**, and synthetic acquisition smoke test at commit `3c9a8855d517d6ed38fbd5f5149ab6a4a47762a5`. Probability files are pair-key ordered and include classes/metadata/fold manifests; no test labels are accepted by the probability generator.
- Completed checkpoint: **6E — baseline orchestration across tasks and modalities**. See `src/crisismmd/orchestration.py`, `scripts/run_baseline_suite.py`, `tests/test_baseline_orchestration.py`, and `docs/06_unimodal_baselines.md`. CI run [46071455761](https://github.com/gul952/datamining/actions/runs/46071455761) passed compileall, **285 tests**, and synthetic acquisition smoke test at commit `78b1d2296763560304314c14545089987c01001a`. The real 16-run suite remains pending real Colab features.
- Completed 7A: core metrics and confidence intervals. See `src/crisismmd/evaluation.py`, `scripts/evaluate_probabilities.py`, `tests/test_evaluation.py`, and `docs/07_evaluation.md`. CI run [46130587712](https://github.com/gul952/datamining/actions/runs/46130587712) passed compileall, **291 tests**, and synthetic acquisition smoke test at commit `7583794d90d6438cdb3752e90d1ad7fabde32bb2`. Real-data metrics remain pending Colab.
- Completed 7B: per-event metrics and safe error analysis. See `src/crisismmd/error_analysis.py`, `scripts/analyze_errors.py`, `tests/test_error_analysis.py`, and `docs/07_evaluation.md`. CI run [46130899924](https://github.com/gul952/datamining/actions/runs/46130899924) passed compileall, **295 tests**, and synthetic acquisition smoke test at commit `339b68d4162ce41809062806e68ee27c8035d459`.
- Completed 7C: timing and baseline comparison table. See `src/crisismmd/comparison.py`, `scripts/build_baseline_table.py`, `tests/test_comparison.py`, and `docs/07_evaluation.md`. CI run [46131150976](https://github.com/gul952/datamining/actions/runs/46131150976) passed compileall, **298 tests**, and synthetic acquisition smoke test at commit `751844b670f2e3ad0836579d5a2058c3cd990caf`. Real rows/figures remain pending Colab model runs and final test metrics.
- Next: review Chunk 8 and Chunk 10. Keep fusion, missing-modality and final project integration within Person 2's assigned scope.
- Real CrisisMMD acquisition is not yet verified; synthetic tests do not represent dataset results. The 2D audit is implemented but its real-data counts remain pending Colab.

## How to run (existing baseline smoke tests)

- `pip install -r requirements-core.txt`
- `python3 -m pytest -q tests`

Re-run these after inspecting the current code; the historical record reports 4 tests passing at Chunk 0, but every continuation must report the current test result, not assume it remains true.

## Constraints and real-data gate

- Sandbox: 1 CPU, ~3 GB RAM, no GPU, and `huggingface.co` is unreachable (D22).
- Synthetic fixtures are for testing code paths only; never report their counts or metrics as CrisisMMD findings.
- Real dataset acquisition, image extraction, neural embeddings, final audit counts, and benchmark metrics need the Colab workflow and must remain pending until the user runs it and the outputs are verified.
- Do not commit raw images, model weights, secrets, or oversized feature files.
- The GitHub App connection can be used for direct repository edits. Colab-side pushes require a token stored only in Colab Secrets; never print, paste, or commit it.
- Keep exact branch names, commit SHAs, test commands/results, and known limitations in each checkpoint's progress/handoff notes.


## 5A structural validation notes

- `validate_feature_alignment` is the common Python API; `scripts/validate_features.py` is the command-line entry point. The 4F notebook calls the API after feature extraction and refuses to proceed to timing/push if it fails or if any rows were filtered.
- It supports dense and sparse stores through the hash-verifying feature-store loader, allows task-label subsets, enforces exact pair-key order within each selected official split, and distinguishes intentional zero-vector rows from invalid numerical output.
- Its JSON/CSV reports are generated atomically. Do not interpret CI fixture counts as CrisisMMD corpus evidence.


## 5B diagnostics notes

- Run `python scripts/diagnose_features.py` after structural validation. Defaults cover the two tasks, all official splits, all four features and bounded t-SNE; use `--skip-tsne` for a faster first pass.
- Output is written to `results/feature_diagnostics/feature_diagnostics.json` and `projection_coordinates.csv`. The module calls the 5A validator before analysing features, uses only task-labelled rows for class geometry, and does not alter source features.
- Cross-modal agreement is the Spearman correlation between pairwise cosine-similarity structures on shared labelled, nonzero rows. It is a descriptive geometry measure, not a multimodal classifier score.


## 5C evidence report notes

- The report builder requires `features/validation/feature_alignment_report.json`, `feature_alignment_by_split.csv`, `label_validation.csv`, plus `results/feature_diagnostics/feature_diagnostics.json` and `projection_coordinates.csv`.
- Default command: `python scripts/build_feature_validation_report.py`. It writes `results/tables/feature_validation.csv`, `cross_modal_agreement.csv`, `feature_validation_manifest.json`, figures under `results/figures/`, and `results/feature_validation_report.md`.
- The report builder will only accept a passing 5A report with zero issues and zero filtered rows, plus a complete 5B report with `source_features_modified: false`. These files must come from the real Colab data run before they are cited as CrisisMMD results.


## 6A experiment contract notes

- `build_experiment_contract` creates one task/feature/classifier contract and uses the selected feature store's exact row order. Its output includes per-split labelled-row indices and label indices, class counts, pair-order hashes, deterministic seeds, train-only balanced weights, and stable output paths.
- `transform_feature_splits` supports the default `none` scaling policy and an optional sparse-compatible StandardScaler fitted on train only. D32 records the rationale for no extra scaling by default.
- Run the contract CLI after real Colab features and label tables exist; it loads hash-verified feature indices, allows cross-task union-index overlap, and refuses a task label pair key appearing in more than one official split or class-map inconsistencies.


## 6B Logistic Regression notes

- The training function deliberately accepts `X_test` but no `y_test`; it produces test probabilities without scoring the test set in the training checkpoint.
- Dev probabilities are from the best-C model fit only on train. Final model is refitted on train+dev with the 6A train-only weights and used for test inference.
- The CLI writes the final estimator and `.metadata.json`. 6D will persist aligned train OOF/dev/test probability files; 7A will calculate test metrics once.


## 6C MLP notes

- `train_mlp_baseline` defaults to hidden widths `[128, 256, 512]`, learning rates `[0.001, 0.0003]`, seeds `[42, 43, 44, 45, 46]`, max epochs 100, patience 10, batch size 128.
- Each seed has its own best checkpoint selected by dev macro-F1. Candidate choice maximises mean best dev macro-F1 across seeds; ties prefer smaller hidden width then higher learning rate.
- Dev probabilities average the five train-only best checkpoints. Final seed models refit on train+dev for their selected epoch counts, using weights computed from train only; test probabilities average those final models. The trainer never accepts test labels.
- The sklearn backend has no dropout; config sets `dropout: null`. Do not claim dropout ablations.


## 6D probability artefacts and handoff

- Run `python scripts/run_oof_probabilities.py --task <humanitarian|informative> --feature <feature-name> --classifier <logistic_regression|mlp>` after real features/labels exist. It runs the matching baseline, produces five-fold train OOF probabilities, and persists dev/test probability outputs from the selected model(s).
- Probability matrices: `results/probabilities/{model_id}_{train_oof|dev|test}.npy`, float32, row-normalised, ordered by the labelled subset of the feature store pair-key index. The matching `classes.json` defines probability-column order.
- Prediction CSVs: `results/predictions/{model_id}_{train_oof|dev|test}.csv`, including `pair_key`, local row, feature row index, predicted class, confidence and OOF fold where relevant.
- Metadata includes pair-key and feature-index hashes, fold hashes/assignments, fold-only weights/scalers, model settings, probability hashes and no-test-label flags. Person 2 must validate these before joining arrays or applying fusion.


## 6E baseline suite handoff

- After 4E/4F and 5A produce valid real feature stores, run `python scripts/run_baseline_suite.py` with the defaults to run all 16 task × feature × classifier experiments.
- It validates all requested feature stores first, then runs each experiment sequentially. Default behaviour continues after failures and records them; use `--stop-on-error` to stop early.
- Inspect `results/tables/baseline_suite_summary.csv` and `results/baseline_suite_manifest.json`; require 16 completed rows and zero failures before treating the baseline suite as complete. The manifest stores source input hashes and all experiment result paths.


## Chunk 8 — informative ablation and dedup sensitivity

- 8A: after the 6E run, execute `python scripts/verify_ablation_coverage.py`. It checks each task/feature/classifier model's locked class order, model metadata, OOF/dev/test probability dimensions and pair-key ordering against the official feature index. Report: `results/tables/ablation_coverage.json`.
- 8B: after the real 2E leakage audit and 7A test probabilities exist, run `python scripts/run_overlap_sensitivity.py --task <task> --model-id <model_id>`. It compares official full-test metrics to a sensitivity-only population excluding test pairs flagged as cross-split duplicates with train. It does not replace the official test results.
- Both are implemented and synthetic-CI-validated; no real CrisisMMD results are claimed yet. CI [46131431505](https://github.com/gul952/datamining/actions/runs/46131431505) passed **303 tests** plus compileall and synthetic acquisition smoke test.


## Chunk 9 — reproducibility and usage

- Read `README.md` for exact install and execution sequence; it separates Colab-only real-data extraction from local baseline/evaluation steps and states the CC BY-NC-SA 4.0 non-commercial/share-alike obligations.
- `make setup`, `make test`, `make smoke` are the quick local commands. `make smoke` is synthetic/offline only.
- `scripts/reproducibility_audit.py --skip-tests --require-clean` validates the checkout's required files, all CLI help entry points and clean Git state; CI runs this after the full test suite and Makefile smoke.
- Chunk 9 CI: [46131826776](https://github.com/gul952/datamining/actions/runs/46131826776), **306 tests**, compileall, `make smoke`, clean checkout and CLI audit all passed.


## Chunk 10 — Person 2 handover package

- `PERSON2_START_HERE.md` is the paste-ready teammate guide. It explains the authoritative per-feature/per-split `row_index.jsonl`, manifests, task label subsets, locked class orders, train OOF/dev/test probability semantics, stacking protocol, image status sidecars and real-data blockers.
- `docs/10_handoff_contract.md` formalises the contract. `scripts/verify_person2_contract.py` verifies one model's pair-key/class/probability alignment; `scripts/verify_ablation_coverage.py` checks a grid.
- `DEFENSE_QA.md` contains 35 evidence-linked viva answers. It avoids claims about metrics that have not been measured on real data.
- `handoff_manifest.json` currently inventories source files with Git blob SHA-1 identifiers and explicitly marks the 12 feature stores pending with expected dimensions. After Colab features/results are pushed, regenerate with `python scripts/build_handoff_manifest.py --repo-root . --output handoff_manifest.json` to obtain SHA-256 file hashes and observed shapes.
- CI [46132365812](https://github.com/gul952/datamining/actions/runs/46132365812) passed compileall, **310 tests**, Makefile smoke and clean-checkout CLI audit. Real-data gates remain pending.


## Final code-level release status (2026-11-28)

- Person 1 source implementation/checkpoint work through 11B is code-level complete on `main`.
- Latest final regression CI: [46132773576](https://github.com/gul952/datamining/actions/runs/46132773576), commit `66ecb6ac77cd2fc57a536ad4d7816c76983c4c6f`: **311 tests passed**, compileall passed, `make smoke` passed, fresh-checkout CLI/clean-tree audit passed, and compliance audit passed **22/22** checks.
- The compliance scan found no tracked raw images, pretrained weights, secrets or files above 90 MiB. The working branch is the intended branch; `main` was not modified.
- **Still required:** run both Colab notebooks on real CrisisMMD, inspect 2D/2E and 5A–5C reports, generate/push derived feature stores, run all 16 real baselines, generate final test/error/timing/overlap reports, regenerate `handoff_manifest.json` with SHA-256 hashes and observed feature shapes.
- No `phase1-handover` tag was created because the real-data gates are not complete. This is intentional; synthetic CI must never be presented as empirical results.

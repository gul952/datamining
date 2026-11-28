# 06 — Unimodal baselines

## 6A — Shared experiment and split contract

Checkpoint 6A defines the experiment metadata and data-order contract consumed by the Logistic Regression and MLP baselines. The implementation is in `src/crisismmd/experiment.py`, the CLI is `scripts/build_experiment_contract.py`, and tests are in `tests/test_experiment_contract.py`.

### Inputs and alignment

The contract is built for one task, one feature representation and one classifier. Inputs are the requested task's label tables split into train/dev/test and the ordered pair IDs from the shared task-union feature stores.

- Only the official splits `train`, `dev`, and `test` are accepted.
- Feature pair IDs must be nonblank and unique within each split. The shared feature stores are task-split unions, so a pair may appear in more than one split folder. This is safe because the experiment contract selects labelled rows from the requested task's own official split; selected labelled train/dev/test keys remain disjoint.
- Label rows must be unique across the requested task's train/dev/test tables, use the matching task `source_split`, refer to feature pair IDs, and have a legal class index/name pair. A task label pair key cannot be assigned to more than one official split.
- The feature-store pair order is authoritative. Label CSVs are reordered to this sequence before producing row indices and target arrays.
- Label tables may cover only the task-labelled subset of the shared master feature index; unlabelled pairs are not fabricated into targets.

The contract persists each split's feature row count, labelled row count, aligned feature-row indices, label indices/names, class counts, and SHA-256 hashes of the feature index and labelled pair order. It does not copy tweet text or image data.

### Class order and weights

Class order is locked to `EXPECTED_LABEL_NAMES` for the selected task, including the official humanitarian eight-class order and informative binary order. The training split must contain every declared class so that output probability columns remain stable.

Balanced class weights use the sklearn convention, computed exclusively from training labels:

[
w_c = \frac{N_{train}}{K \cdot n_{c,train}}
]

Dev and test labels are recorded for split alignment and later evaluation, but they are not inputs to class-weight calculation or hyperparameter selection. The contract fixes `tune_on=dev`, `final_evaluation_on=test`, and `test_labels_used_for_model_selection=false`.

### Reproducibility and scaling

- Global seed: 42.
- MLP seeds: 42, 43, 44, 45, 46.
- Stable model ID: `{task}__{feature_name}__{classifier}`.
- Probability paths: `results/probabilities/{model_id}_{train_oof|dev|test}.npy`.
- Prediction paths: `results/predictions/{model_id}_{train_oof|dev|test}.csv`.
- Model path: `results/models/{model_id}.joblib`.
- Selection metric: dev macro-F1.

Decision D32 sets **no additional scaling by default** because all selected representations are already L2-normalised at the row level (including TF-IDF). This preserves the extractor output and sparse TF-IDF representation. An optional `standard` policy is available and uses `StandardScaler(with_mean=False)` fitted on train only, then applied unchanged to dev/test. The helper returns new transformed matrices and never modifies the source arrays.

### Build a contract

After real features and label tables exist:

```bash
python scripts/build_experiment_contract.py \
  --processed-dir data/processed \
  --features-dir features \
  --task humanitarian \
  --feature text_mpnet \
  --classifier logistic_regression
```

The CLI uses the selected feature store's hash-verified row indexes and writes `results/experiments/{model_id}/experiment_contract.json`. Repeat for each task/feature/classifier combination during baseline orchestration.

Python API:

```python
from crisismmd.experiment import build_experiment_contract

contract = build_experiment_contract(
    task="informative",
    feature_name="text_tfidf",
    classifier="logistic_regression",
    labels_by_split=labels_by_split,
    feature_pair_ids_by_split=feature_pair_ids_by_split,
    scaling_policy="none",
)
```

### Tests and verification

Tests cover exact balanced weights, fixed class order, stable model IDs/probability paths, shuffled label-table rows, cross-task feature-index overlap with task-specific label isolation, orphan IDs, invalid class-index/name mappings, missing training classes, dev/test label changes not affecting training weights, and sparse train-only scaler fitting.

The latest verified CI run is [46069367480](https://github.com/gul952/datamining/actions/runs/46069367480), commit `3081af0e15464806f846ebad93aa1fbe320e095c`. It passed compileall, **262 tests**, and the synthetic acquisition smoke test. The contract tests use synthetic inputs; real-data feature indices and labels remain pending Colab.

## Next: 6B — Logistic Regression

The next checkpoint implements dense and sparse Logistic Regression baselines, dev-only C selection by macro-F1, approved train refitting, and model/metadata persistence using this contract.


## 6B — Logistic Regression baseline

Implementation: `train_logistic_regression_baseline` in `src/crisismmd/models.py`; command: `scripts/run_logistic_regression.py`; tests: `tests/test_logistic_regression.py`.

### Procedure

1. Validate non-empty dense or sparse train/dev/test matrices, finite values, matching feature dimensions, row-aligned integer labels, complete train class coverage, and positive finite class weights/C candidates.
2. Fit one `LogisticRegression(solver="lbfgs")` estimator per configured C candidate on **train only**, using the balanced class weights computed by 6A from train labels only.
3. Compute macro-F1 on dev and choose the highest-scoring C. Ties are resolved deterministically in favour of the smaller C.
4. Keep dev predictions/probabilities from the selected train-only estimator. This keeps the dev output out-of-sample relative to model fitting.
5. Refit the selected C on **train + dev** with the unchanged class weights from train only. This final estimator is used to produce test probabilities and is persisted for deployment/reporting. The function does not accept test labels, so test labels cannot enter model fitting or C selection.

This defines the model-selection vs final-fit boundary: dev selects C; train+dev refit after selection; test is inference-only in this checkpoint. Test metrics are calculated in 7A, not here.

### Probability class order and persistence

Sklearn's `classes_` output is explicitly mapped into the locked 6A class order before probabilities are returned. Every probability row must be finite and sum to one. The final estimator is stored at the model path from the experiment contract; an adjacent `.metadata.json` stores the C grid/results, chosen C, dev macro-F1, class order/weights, split counts, convergence/iteration information, seeds, dimensions and timing values. Probability arrays are returned in memory for 6D to persist under the stable `train_oof`, `dev` and `test` names.

Run one experiment:

```bash
python scripts/run_logistic_regression.py \
  --processed-dir data/processed \
  --features-dir features \
  --task humanitarian \
  --feature text_mpnet
```

The defaults use the D07 C grid (0.01, 0.1, 1, 10, 100), max 2,000 iterations and seed 42. Use `--scaling standard` only as a deliberate train-fit ablation; no additional scaling is the D32 default.

### Timing and diagnostics

Each C candidate records fit and dev-predict time, convergence status and iteration count. The final train+dev refit and test-inference time are also recorded. Wall-clock timing is diagnostic metadata and is not expected to be bit-for-bit deterministic.

### Verification

Tests cover dense and sparse matrices, stable probability class ordering and row sums, deterministic C selection and predictions/probabilities, missing classes, invalid C, misaligned labels, dimension mismatch, and joblib+metadata round-trip.

The latest verified branch-head CI run is [46069807377](https://github.com/gul952/datamining/actions/runs/46069807377), commit `dac38d1126ddf8b3086b379ca6e9b8f6532af9ad`. It passed compileall, **268 tests**, and synthetic acquisition smoke test. The initial determinism test compared wall-clock timings exactly; it was corrected to compare model selection/iteration/probability results while retaining timing capture. These are synthetic code-path tests, not real CrisisMMD performance results.


## 6C — Weighted five-seed MLP baseline

Implementation: `train_mlp_baseline` and its helpers in `src/crisismmd/models.py`; CLI: `scripts/run_mlp.py`; tests: `tests/test_mlp.py`.

### Backend choice and weighted training

D21 selects the lightweight scikit-learn backend for sandbox compatibility. The implementation uses `sklearn.neural_network.MLPClassifier` with a single ReLU hidden layer, Adam optimiser and log-loss (cross-entropy). Train-derived class weights from 6A are converted to per-row `sample_weight` values and passed on every training epoch.

The training loop uses `partial_fit` for one epoch at a time and evaluates dev macro-F1 after each epoch. Scikit-learn documents `partial_fit` as a single iteration update and supports `sample_weight` on it from version 1.7; this is why `requirements-core.txt` requires scikit-learn 1.7 or newer. See the [MLPClassifier API](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html).

### Search and early stopping

Default grid and controls follow `configs/config.yaml`:

- Hidden widths: 128, 256, 512.
- Learning rates: 0.001, 0.0003.
- Seeds: 42, 43, 44, 45, 46.
- Maximum 100 epochs; dev-macro-F1 patience 10; batch size 128; Adam; ReLU; `alpha=0.0001`.

For every hidden-width/learning-rate candidate and every seed, the model trains on train only. After each epoch it computes dev macro-F1. The best per-seed checkpoint is retained, and training stops after the configured number of epochs without a meaningful improvement. Candidate selection uses the **mean best dev macro-F1 across the five seeds**; ties prefer the smaller hidden layer, then the higher learning rate.

To bound memory, models for non-winning candidates are released after their per-seed metrics are recorded. Only the winning candidate's five best train-only checkpoints are retained long enough to create the dev probability ensemble.

### Final refit and outputs

For the winning candidate, the final five models are separately refitted on train+dev for the best epoch count found for each corresponding seed. The same class weights computed from train only are applied to both train and dev rows. Test labels are not accepted by the trainer.

- Dev probabilities are the mean of the five best checkpoints trained only on train.
- Test probabilities are the mean of the five final models refitted on train+dev.
- Probability columns follow the locked 6A class order and each row is checked to be finite and sum to one.
- The five final seed models are persisted separately (for example `{model_id}_seed42.joblib`) and a shared `.metadata.json` records search results, best epochs, class weights/order, seeds, timings, and the train/dev/test boundary.

Run one experiment:

```bash
python scripts/run_mlp.py \
  --processed-dir data/processed \
  --features-dir features \
  --task humanitarian \
  --feature text_mpnet
```

`--hidden-grid`, `--learning-rate-grid`, `--seeds`, `--max-epochs`, `--patience`, `--batch-size`, and `--scaling` allow controlled alternatives. The default five seeds remain 42–46.

### Dropout limitation (explicit)

The selected scikit-learn MLPClassifier backend does not implement dropout. We therefore do **not** apply or simulate dropout, and the config sets `dropout: null` (D34). The search retains the hidden-width and learning-rate dimensions supported by this backend. This is a documented implementation trade-off, not a claim that dropout was evaluated.

### Verification and evidence boundary

Tests cover dense and sparse matrices, train-only class weights, dev early stopping metadata, five-seed default, deterministic candidate selection and probability outputs, probability class order/row sums, final seed-model serialization and invalid alignment/settings.

The latest verified CI run before the final config-consistency test is [46070531243](https://github.com/gul952/datamining/actions/runs/46070531243), commit `c2dfe0e9641f7464e93f856847a0ac7111002cc0`. It passed compileall, **275 tests**, and synthetic acquisition smoke test. The config cleanup was a subsequent commit and is being covered by a YAML contract test before 6C is marked DONE.

No real CrisisMMD model scores, timings, or feature quality findings are claimed from these synthetic tests.


6C is complete at the code/CI level. Real model fitting, model-selection metrics, timings and prediction arrays are not available until real feature files are generated and the baseline commands run. CI synthetic fixtures prove the code path only; do not quote them as CrisisMMD results.


## 6D — Out-of-fold probabilities and probability artefacts

Implementation: `generate_oof_probability_artifacts` in `src/crisismmd/probabilities.py`; CLI: `scripts/run_oof_probabilities.py`; tests: `tests/test_oof_probabilities.py`.

### Train OOF design

The CLI runs the relevant 6B/6C baseline to recover the selected hyperparameters and full-train dev/test probabilities, then generates **five-fold stratified out-of-fold predictions for the task-labelled train rows**.

For each fold:

- Validation rows are held out completely from model fitting and fold-level class-weight calculation.
- Balanced class weights are recomputed from that fold's fit rows only.
- Logistic Regression uses the dev-selected C and fits only on fold-train rows.
- MLP uses the dev-selected hidden width/learning rate and five seeds. Each fold model is trained on fold-train rows and uses the fixed official dev split for epoch early stopping; its OOF validation fold is never used for stopping.
- If optional standard scaling is selected, a fresh `StandardScaler(with_mean=False)` is fitted separately on each fold's fit rows and applied to that fold's validation rows (and to dev inputs for MLP stopping). It is not fitted on the full train matrix for OOF prediction.

Every labelled training row must receive exactly one OOF prediction. The generator fails on missing/duplicate fold assignments, class support smaller than the requested fold count, split overlap, bad probability rows or pair-key misalignment.

### Dev and test probabilities

The dev and test arrays are supplied by the 6B/6C baseline:
- Dev probabilities come from the selected model(s) fitted on train only.
- Test probabilities come from the final model(s) refitted on train+dev.
- The generator does **not** accept test labels. Test probabilities are inference outputs only; 7A is responsible for the final test evaluation.

### Output contract

For `model_id = {task}__{feature}__{classifier}`:

- `results/probabilities/{model_id}_train_oof.npy`
- `results/probabilities/{model_id}_dev.npy`
- `results/probabilities/{model_id}_test.npy`
- `results/probabilities/{model_id}_metadata.json`
- `results/probabilities/classes.json`: model ID to ordered class-name mapping.
- `results/predictions/{model_id}_{train_oof|dev|test}.csv`: pair key, local row, original feature-row index, predicted class/index, confidence, and the OOF fold for train rows.

All probability arrays are float32, finite, row-normalised and column-aligned to the 6A `class_order`. Metadata stores per-split row counts and pair-key/index hashes, fold assignments, fit/validation pair-key hashes, fold-specific class weights/scaler metadata, model parameters, timing, file hashes and the explicit `test_labels_accepted: false` flag. Each output file is written atomically.

Run one experiment:

```bash
python scripts/run_oof_probabilities.py \
  --processed-dir data/processed \
  --features-dir features \
  --task humanitarian \
  --feature text_mpnet \
  --classifier logistic_regression
```

Use `--classifier mlp` for the five-seed MLP; `--folds` defaults to 5. If a class has fewer labelled training examples than the fold count, reduce `--folds` explicitly rather than allowing invalid stratification.

### Verification and limitations

Tests exercise LR OOF generation, MLP fold-specific dev stopping, fold-only class weights/scalers, exact one-fold-per-training-row coverage, probability sums, aligned prediction CSVs, persisted class mapping and checksums, insufficient class support, overlapping split keys, invalid probabilities, and the absence of any test-label argument.

The latest verified branch-head CI run is [46071150134](https://github.com/gul952/datamining/actions/runs/46071150134), commit `3c9a8855d517d6ed38fbd5f5149ab6a4a47762a5`. It passed compileall, **281 tests**, and synthetic acquisition smoke test. Synthetic fixture success does not establish that the real CrisisMMD baseline probabilities have been generated.

Person 2 should consume the arrays only when their metadata and class order match the chosen task/feature/model. Do not join probability arrays by row number across different models without verifying the saved pair-key SHA-256/order.


## 6E — Deterministic baseline suite

Implementation: `src/crisismmd/orchestration.py`; CLI: `scripts/run_baseline_suite.py`; tests: `tests/test_baseline_orchestration.py`.

The suite orchestrator runs the selected task × feature × classifier combinations in deterministic nested order. Defaults cover both tasks (`humanitarian`, `informative`), all four unimodal feature sets (`text_mpnet`, `text_tfidf`, `image_clip`, `image_resnet50`) and both classifiers (`logistic_regression`, `mlp`): 16 experiments total.

Before starting any model process, it invokes the 5A feature-alignment validator over the requested features and all official splits. A failed, incomplete, nonzero-issue or filtered-row preflight aborts the suite before training. The input manifest hashes the master pair table, task-label tables and feature-store manifests.

Each experiment runs the 6D OOF probability CLI as a subprocess. By default the suite continues after an individual failure, writes an updated summary CSV after every attempt, and records the failure text and elapsed time. `--stop-on-error` opts into stopping at the first failed experiment. The final JSON manifest records requested/attempted/completed/failed counts, settings, input hashes, preflight result and per-experiment artifact paths. A nonzero exit status is returned if any experiment fails.

Run the full suite after the Colab feature extraction and validation steps:

```bash
python scripts/run_baseline_suite.py \
  --processed-dir data/processed \
  --features-dir features \
  --output-dir results
```

Useful subsets can be run with `--tasks`, `--features`, and `--classifiers`. Use `--scaling standard` to request fold-local scaling and `--folds N` to adjust the OOF fold count where class support requires it.

Outputs:
- `results/tables/baseline_suite_summary.csv` — one row per attempted experiment.
- `results/baseline_suite_manifest.json` — complete run settings, preflight and input hashes, per-experiment outcomes and paths.
- Individual probability arrays, prediction CSVs and metadata remain under the 6D paths.

Verification: branch-head CI run [46071455761](https://github.com/gul952/datamining/actions/runs/46071455761), commit `78b1d2296763560304314c14545089987c01001a`, passed source/script/test compilation, **285 tests**, and synthetic acquisition smoke test. The tests use mocked preflight/experiment subprocesses; the 16 real experiments have not yet been run against downloaded CrisisMMD features.

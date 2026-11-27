# 06 — Unimodal baselines

## 6A — Shared experiment and split contract

Checkpoint 6A defines the experiment metadata and data-order contract consumed by the Logistic Regression and MLP baselines. The implementation is in `src/crisismmd/experiment.py`, the CLI is `scripts/build_experiment_contract.py`, and tests are in `tests/test_experiment_contract.py`.

### Inputs and alignment

The contract is built for one task, one feature representation and one classifier. Inputs are the task label tables split into train/dev/test and the ordered pair IDs from the selected feature-store split.

- Only the official splits `train`, `dev`, and `test` are accepted.
- Feature pair IDs must be nonblank, unique within each split, and disjoint across the three splits.
- Label rows must be unique, use the matching `source_split`, refer to feature pair IDs, and have a legal class index/name pair.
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

Tests cover exact balanced weights, fixed class order, stable model IDs/probability paths, shuffled label-table rows, split overlap, orphan IDs, invalid class-index/name mappings, missing training classes, dev/test label changes not affecting training weights, and sparse train-only scaler fitting.

The latest verified CI run is [46069367480](https://github.com/gul952/datamining/actions/runs/46069367480), commit `3081af0e15464806f846ebad93aa1fbe320e095c`. It passed compileall, **262 tests**, and the synthetic acquisition smoke test. The contract tests use synthetic inputs; real-data feature indices and labels remain pending Colab.

## Next: 6B — Logistic Regression

The next checkpoint implements dense and sparse Logistic Regression baselines, dev-only C selection by macro-F1, approved train refitting, and model/metadata persistence using this contract.

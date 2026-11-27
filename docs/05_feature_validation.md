# 05 — Feature validation

## Purpose and evidence boundary

Checkpoint **5A (structural and pair-alignment validation)** implements the shared integrity gate for the feature store created by 4F. It verifies that every stored feature row still refers to the intended tweet-image pair, that task labels map to the correct official split, and that the saved numeric representations obey their extractor contracts.

The implementation is exercised using deliberately small synthetic fixtures in CI. This proves the validation code and its failure paths; it is **not** a report of real CrisisMMD corpus counts or feature quality. Real-data evidence is produced only after the Colab 4E/4F workflow has completed and the generated feature files have been pushed.

## Inputs and row contract

Expected input layout:

```text
data/processed/
  master_pairs.csv
  humanitarian_labels.csv
  informative_labels.csv
features/
  text_mpnet/{train,dev,test}/
  text_tfidf/{train,dev,test}/
  image_clip/{train,dev,test}/
  image_resnet50/{train,dev,test}/
    image_status.jsonl        # image features only
```

- `master_pairs.csv` is the row-order authority within each official split. Its `pair_key` values must be nonblank and globally unique, and `source_split` must be one of `train`, `dev`, or `test`.
- Each feature split must contain exactly the master split's ordered `pair_key` sequence. Equal row counts without exact ID/order equality do not pass.
- Task label tables are allowed to cover only the subset of master pairs labelled for that task. They must have valid unique pair keys, refer to known master pairs, match the source split, and use the official class index/name mapping.
- The master table's globally unique pair key plus its single official `source_split` assignment makes a pair's split membership explicit. No rows are silently removed; the report records `rows_filtered: 0`.

## Checks implemented in 5A

| Area | Validation |
|---|---|
| Master table | Required columns; non-empty table; nonblank, unique pair keys; supported non-null split names |
| Task labels | Both tasks present; required columns; no blank/duplicate keys, orphan rows, split mismatch or invalid class index/name |
| Feature storage | Loads each split through the SHA-256-verifying feature store; catches missing/corrupt/incompatible stores |
| Row alignment | Exact ordered pair-key equality and feature row count against the master split |
| Feature shape | MPNet 768, CLIP 512, ResNet-50 2048; TF-IDF positive dimensionality and consistent columns across splits |
| Numeric safety | All values finite; zero rows counted; nonzero rows satisfy L2 tolerance (default 0.002) |
| Representation metadata | TF-IDF records `norm='l2'`; neural features record `l2_normalized=true` |
| MPNet zero semantics | Empty/clean-to-empty text has a zero vector; non-empty text is not silently represented by an all-zero vector |
| Image sidecars | Sidecar exists; SHA-256 matches the feature manifest; pair-key order and row count match; status values are valid and encoded-vs-zero-vector semantics agree |

Zero vectors are not treated as generic failures: they are expected for empty text and invalid/unavailable image rows under the locked row-preservation contract. Any encoded image row, however, must have a nonzero representation.

## Run it

From the repository root after real feature files have been generated:

```bash
python scripts/validate_features.py \
  --processed-dir data/processed \
  --features-dir features \
  --output-dir features/validation
```

The command exits nonzero on validation errors. `--allow-issues` is available for diagnostic/report-generation workflows where a failing report should be written without failing the shell command. The Python API also accepts a selected subset of official splits/features for targeted checks; subset validation does not require unselected official splits to be present in the input master table.

Equivalent API:

```python
from crisismmd.validation import validate_feature_alignment

report = validate_feature_alignment(
    processed_dir="data/processed",
    features_dir="features",
    output_dir="features/validation",
)
assert report["status"] == "complete"
```

## Outputs

When `output_dir` is supplied, the validator writes atomically:

- `feature_alignment_report.json`: schema version, status, input roots, selected splits/features, master row counts, task-label summaries, per-split/per-feature shapes, dtypes, zero/nonzero counts, observed nonzero L2 ranges, matrix hashes, image-sidecar counts, and issue details.
- `feature_alignment_by_split.csv`: one row per successfully loaded split/feature combination.
- `label_validation.csv`: one row per task/split with labelled and unlabelled counts and class counts.

The report is designed to preserve evidence and make failures inspectable. A failure is never converted into a success by filtering rows.

## Tests and current verification

Tests: `tests/test_feature_validation.py`.

Coverage includes a passing aligned dense/sparse feature store, legal subset labels, selected split validation, deliberately corrupted pair order/count/dimensions/values/labels/sidecars, zero-vector semantics, and invalid tolerance/settings.

The latest verified CI run for branch `phase1/person1-work` is [46066009425](https://github.com/gul952/datamining/actions/runs/46066009425), commit `6a4b4220cafe693bc50191c201d684316ba251ec`. It passed:

- `python -m compileall -q src scripts tests`
- `python -m pytest -q tests`: **244 passed**
- the synthetic acquisition smoke test

This CI run used synthetic fixtures. It does not establish that the real CrisisMMD download, pretrained model inference, feature extraction, or real-data validation has run successfully.

## Next validation work

- **5B** adds representation diagnostics (variance, duplicate-row review, labelled nearest-neighbour/centroid diagnostics, bounded projections and cross-modal agreement) without modifying stored feature matrices.
- **5C** consolidates structural and diagnostic outputs into the report table/figures and updates the final validation evidence after 5B exists.

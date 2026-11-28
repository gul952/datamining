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

- `master_pairs.csv` has one globally unique row per `pair_key`, plus `humanitarian_source_split` and `informative_source_split`. Each task column records that task's official assignment. The legacy `source_split` consensus column is blank when they disagree.\n- Each feature split contains the union of master pairs assigned to that split by either task. A pair can therefore occur in multiple feature split folders; its task label row still appears in only the task's own official split.
- Each feature split must contain exactly the ordered `pair_key` sequence selected by the task-split union rule. Equal row counts without exact ID/order equality do not pass.
- Task label tables are allowed to cover only the subset of master pairs labelled for that task. They must have valid unique pair keys, refer to known master pairs, match that task's own split column, and use the official class index/name mapping. Shared feature-index overlap across split folders does not permit a task's label to cross its official split.
- The master table's globally unique pair key plus its two explicit task split assignments makes both tasks' split memberships auditable. Validation checks feature-store union alignment and each task-label split independently. No rows are silently removed; the report records `rows_filtered: 0`.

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


## 5B — Numerical and representation diagnostics

Checkpoint 5B adds a read-only diagnostic pass after the structural 5A gate. The implementation is in `src/crisismmd/feature_diagnostics.py`, tests in `tests/test_feature_diagnostics.py`, and CLI in `scripts/diagnose_features.py`.

### Metrics

For each selected task, official split and feature matrix, the diagnostic pass records:

- Per-dimension variance summaries: minimum, median, mean and maximum variance, count of zero/near-zero variance dimensions, and the lowest-variance dimension indices/values.
- Rounded row-fingerprint duplicate groups, distinguishing repeated zero vectors (which may be expected for empty or unavailable modalities) from repeated nonzero vectors.
- Labelled nearest-neighbour same-class fraction using cosine distance, with a deterministic bounded query sample.
- Class-centroid geometry: mean inter-class cosine distance, mean within-class-to-centroid cosine distance, and their ratio when both are defined.
- Bounded PCA-style 2-D projections (PCA for dense matrices, TruncatedSVD for sparse matrices) and optional t-SNE projections. t-SNE is capped by the configured projection sample count and pre-reduced to at most 50 dimensions.
- Cross-modal agreement on common labelled, nonzero pair rows: Spearman correlation between the upper-triangle pairwise cosine-similarity structures for each feature-space pair. This is a geometry comparison, not a fusion score or predictive metric.

All class-dependent diagnostics use only task-labelled rows in the selected official split. Zero feature rows are excluded from geometric metrics but are counted and reported. Results are descriptive diagnostics and do not replace model evaluation.

### Run it

Run after 5A passes:

```bash
python scripts/diagnose_features.py \
  --processed-dir data/processed \
  --features-dir features \
  --output-dir results/feature_diagnostics
```

The default command covers both tasks, all three official splits and all four feature representations. t-SNE uses a deterministic bounded sample (400 rows by default). For a faster first pass, add `--skip-tsne`; PCA-style projection, variance, duplicates, nearest neighbours, centroid geometry and cross-modal agreement still run. Options allow smaller feature/task/split subsets and projection/nearest-neighbour caps.

### Outputs

- `results/feature_diagnostics/feature_diagnostics.json`: nested task/split/feature summaries, class and zero-row counts, metric statuses/reasons, cross-modal similarity agreement, and the settings used.
- `results/feature_diagnostics/projection_coordinates.csv`: bounded projection points, including task, split, feature, method, source-row index, label and two coordinates. The CSV contains no tweet text or image content.

The orchestrator first calls the 5A structural validator and hash-verifying feature store loader. It does not rewrite, normalise, filter or otherwise mutate source feature files. The report explicitly records `source_features_modified: false`.

### Tests and verification

The 5B tests exercise dense and sparse matrices, class-separated synthetic examples, variance/duplicate metrics, nearest-neighbour purity, centroid separation, deterministic PCA/t-SNE, small-sample skips, cross-modal similarity agreement, non-finite and misaligned input rejection, report writing, and unchanged feature-store hashes.

The final verified CI run is [46068740748](https://github.com/gul952/datamining/actions/runs/46068740748), commit `1a16471462a1178ef51d57405e642857db6755de`. It passed compileall, **251 tests**, and the synthetic acquisition smoke test. As with 5A, this is synthetic fixture evidence only; real feature diagnostics remain pending the Colab 4E/4F run.

## 5C — Validation report and evidence outputs

5C consolidates the 5A structural report and 5B diagnostics into a human-readable report, a tidy summary table, and plots. It must report the exact inputs and generated files, and must distinguish skipped/undefined metrics from failures or real-data evidence.


## 5C — Consolidated validation report and evidence outputs

Checkpoint 5C is implemented in `src/crisismmd/validation_report.py`, exposed through `scripts/build_feature_validation_report.py`, and covered by `tests/test_validation_report.py`.

### Run it

After 5A and 5B have completed successfully:

```bash
python scripts/build_feature_validation_report.py \
  --alignment-dir features/validation \
  --diagnostics-dir results/feature_diagnostics \
  --tables-dir results/tables \
  --figures-dir results/figures \
  --report results/feature_validation_report.md
```

The builder refuses to produce a passing report if the 5A structural gate is missing/failed, has issues, or reports filtered rows. It also requires a complete 5B report with the explicit non-mutation declaration and checks the expected CSV/report schemas.

### Generated artefacts

- `results/tables/feature_validation.csv`: one row per task/split/feature with structural row/dimension/norm fields, zero-row counts, variance summaries, duplicate-row counts, nearest-neighbour class-purity status/value, centroid geometry, and PCA/t-SNE status/sample sizes.
- `results/tables/cross_modal_agreement.csv`: one row per task/split/feature-space pair with aligned sample counts and pairwise-similarity Spearman correlation or an explicit skipped status.
- `results/tables/feature_validation_manifest.json`: completion status, expected coverage, row counts, actual artefact paths, known limitations, and SHA-256 hashes of the 5A/5B input files.
- `results/figures/feature_validation_variance.png`: median per-dimension variance comparison.
- `results/figures/feature_projection_{task}_{feature}.png`: split-by-method projection panels for bounded PCA/TruncatedSVD and t-SNE samples.
- `results/feature_validation_report.md`: human-readable completion status, input coverage, generated artefacts, interpretation cautions, and evidence-input hashes.

Skipped or undefined diagnostics remain explicitly marked; they are never represented as a zero score. The report labels nearest-neighbour purity, centroid geometry and cross-modal similarity correlation as descriptive diagnostics, not predictive model scores. Projection figures are bounded visual samples and must not be over-interpreted as global separability.

### Tests and verification

Tests create controlled 5A/5B evidence inputs and verify the summary-table schema, cross-modal table, manifest, figures, Markdown report, and rejection of a failed structural gate or a false non-mutation declaration.

The latest verified CI run is [46069071860](https://github.com/gul952/datamining/actions/runs/46069071860), branch `phase1/person1-work`, commit `767db02a36faf771c1f127ab5f276235f9b71947`. It passed compileall, **254 tests**, and the synthetic acquisition smoke test. CI fixtures are synthetic; run this report builder against the Colab-generated real CrisisMMD evidence before claiming real-data validation complete.

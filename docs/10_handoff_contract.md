# 10 — Person 2 handoff contract

## 10A — Feature and experiment contract

The authoritative feature row order is stored per representation and split in `features/{feature}/{split}/row_index.jsonl`, verified by the accompanying `manifest.json`. The feature manifest includes matrix shape/dtype, row-index and matrix SHA-256 hashes, extractor metadata and part inventory. There is no single cross-modality row number contract outside these pair-key indexes.

Task labels are separate (`data/processed/humanitarian_labels.csv`, `informative_labels.csv`) with columns `pair_key, source_split, label_index, label_name`; `source_split` in each file is authoritative for that task. The master table stores `humanitarian_source_split` and `informative_source_split` independently. Shared feature split folders contain the union of both task populations, so the same `pair_key` can occur in more than one feature folder. To construct a model input, take the feature pair-key sequence for one split and select only keys in that task's label table whose `source_split` equals that same split; never infer a task split from the compatibility `master_pairs.csv.source_split` field or assume label CSV ordering.

Locked class order is recorded in `results/probabilities/classes.json` and repeated in each model metadata file. The official order is fixed in `src/crisismmd/data.py::EXPECTED_LABEL_NAMES`. The probability arrays have one column per class in this exact order.

Model ID format: `{task}__{feature}__{classifier}`. Train OOF, dev and test probability arrays are stored at `results/probabilities/{model_id}_{train_oof|dev|test}.npy`; the corresponding prediction CSVs are under `results/predictions/`. Train OOF gives one out-of-fold probability row per labelled training pair. Dev outputs come from train-only selected models; test outputs come from the final train+dev refit. The probability generator accepts no test labels.

Before fusion, verify all base models use the same task label population or explicitly align/intersect by pair key and report any reduced population. Verify pair-key order and class order for every array. For stacking, fit the meta-learner on train OOF probabilities, tune on dev probabilities, and evaluate test probabilities once. Never fit a stacker on in-fold training predictions or use test labels for selection.

Use `scripts/verify_person2_contract.py --task humanitarian --feature text_mpnet --classifier logistic_regression` for a one-model machine check. It verifies feature manifest/index, model class metadata, class-map order, OOF/dev/test probability shapes and exact pair-key sequence. `scripts/verify_ablation_coverage.py` checks the selected task × feature × classifier grid.

Example loader code is included in `PERSON2_START_HERE.md` section 7. The image status sidecars at `features/image_{clip,resnet50}/{split}/image_status.jsonl` are part of the contract; they must be used to identify invalid/missing images for Person 2's missing-modality work. A zero vector is not automatically a valid semantic image embedding.

## 10C — Handoff inventory

`handoff_manifest.json` records a tracked-file inventory, Git blob hashes, expected feature-store paths/dimensions, official splits and expected class orders. At the time of this initial manifest, real feature stores and baseline outputs are deliberately marked pending because the user has not yet run Colab. These expected dimensions are not observed shapes.

To regenerate a local SHA-256 inventory and capture observed feature-store shapes after real artifacts are committed, run:

```bash
python scripts/build_handoff_manifest.py --repo-root . --output handoff_manifest.json
```

Regenerate this manifest after the final real feature/model outputs are pushed. Inspect `real_data_status`, `feature_stores`, and tracked file hashes before sending it to Person 2.
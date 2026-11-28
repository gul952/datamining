# Person 2 — Start Here (CrisisMMD Phase 1 handoff)

**Person 1 has completed the implementation and synthetic CI gates for data acquisition/auditing, text/image feature pipelines, feature validation, unimodal baselines, OOF probabilities, evaluation, timing tables, ablation coverage, dedup sensitivity, and reproducibility tooling.** Real CrisisMMD download/feature/model outputs still require the user-run Colab notebooks. Do not interpret synthetic CI as benchmark results.

## 1. Read these first

1. `README.md` — setup and exact execution order.
2. `HANDOFF.md` — current branch state and artifact contract.
3. `HANDOFF_PLAN.md` — full scope, decisions, acceptance gates and responsibility split.
4. `PROGRESS.md` — latest checkpoint/CI status and real-data blockers.
5. `DECISIONS.md` — locked design decisions.
6. `docs/04_colab_run_guide.md` — real-data Colab execution.
7. `docs/06_unimodal_baselines.md`, `docs/07_evaluation.md`, `docs/09_reproducibility.md` — model/evaluation/artifact details.

## 2. Branch and ownership

- Integrated branch: `main` (Person 1 work was merged into it). Person 2 should create a separate branch from `main` (for example `phase2/person2-work`) and merge back by pull request; do not edit Person 1 feature or result files.
- Person 1: dataset approval/formulation, data audit, text/image preprocessing, feature validation, unimodal baselines and their evaluation/handover.
- Person 2: multimodal fusion, missing-modality experiments, complexity analysis, final integrated plots/interpretation and demo.
- Keep the same humanitarian primary task and official split protocol in fusion as in the unimodal baselines. Secondary informative task is supplementary.

## 3. Real-data gate before modelling

Run in Colab, in order:

1. `notebooks/04_colab_download_audit.ipynb` — downloads both task configurations/all official splits, builds master/label tables, runs 2D/2E audits and writes provenance.
2. `notebooks/04_colab_feature_extraction.ipynb` — generates four feature stores and validates all splits; optionally pushes only derived `features/` artefacts.

Require the 4E audit summary, 5A/5B/5C reports, complete feature manifests, exact pair-key ordering, zero filtered rows and zero validation issues before using features. Review actual leakage/duplicate reports. Preserve raw annotations/images privately in Drive; never commit them. If a real-data gate fails, stop and resolve it rather than use a synthetic fixture.

## 4. Feature-store contract

Each feature is a separate directory with one store per official split:

| Feature | Modality | Dimensions | Notes |
|---|---|---:|---|
| `text_mpnet` | text | 768 | `sentence-transformers/all-mpnet-base-v2`, float32, L2-normalised |
| `text_tfidf` | text | corpus-dependent | sparse CSR, word 1–2 grams, max 20,000, vocabulary fitted on train only |
| `image_clip` | image | 512 | OpenCLIP ViT-B/32 QuickGELU, OpenAI weights, float32, L2-normalised |
| `image_resnet50` | image | 2048 | Torchvision ResNet-50 ImageNet V2 pooled representation |

Path: `features/{feature}/{train|dev|test}/`. `load_feature_split(path)` from `crisismmd.feature_store` returns `(matrix, pair_keys, manifest)`. The `pair_keys` order is authoritative for every matrix. The manifest includes `shape`, `dtype`, `row_index_sha256`, `matrix_sha256`, parts and extractor metadata. Large matrices may be stored in multiple parts. Do not infer pair alignment from independent CSV row numbers.

Image stores also include `image_status.jsonl`, ordered by the same pair keys. Zero vectors/status fields preserve invalid/missing image rows; Person 2's missing-modality analysis should use these statuses rather than assume every zero vector is a semantic image embedding.

## 5. Labels and class order

Label files:

- `data/processed/humanitarian_labels.csv`
- `data/processed/informative_labels.csv`

Columns: `pair_key, source_split, label_index, label_name`; `source_split` is authoritative within that task. `master_pairs.csv` separately stores `humanitarian_source_split` and `informative_source_split`. Feature split folders contain the union of both task populations, so a pair may occur in more than one folder if the tasks assign it differently. For a model, take the pair-key list for one feature split and join only that task's label rows with the same `source_split`; never infer its task split from the compatibility master `source_split` column. Join by `pair_key`; do not assume label CSV row order equals feature order.

Locked class orders:

- Humanitarian: `affected_individuals`, `infrastructure_and_utility_damage`, `injured_or_dead_people`, `missing_or_found_people`, `not_humanitarian`, `other_relevant_information`, `rescue_volunteering_or_donation_effort`, `vehicle_damage`.
- Informative: `informative`, `not_informative`.

`results/probabilities/classes.json` maps each model ID to the exact probability-column order. Verify this before combining probabilities.

## 6. Probability contract for fusion/stacking

Model ID: `{task}__{feature}__{classifier}`, where classifier is `logistic_regression` or `mlp`.

| File | Meaning |
|---|---|
| `results/probabilities/{model_id}_train_oof.npy` | Each labelled training row predicted exactly once by a fold model that did not train on it |
| `results/probabilities/{model_id}_dev.npy` | Dev probabilities from the selected model(s) fitted on train only |
| `results/probabilities/{model_id}_test.npy` | Test probabilities from final model(s) refitted on train+dev |
| `results/predictions/{model_id}_{train_oof,dev,test}.csv` | Pair-key ordered prediction records; train rows include `oof_fold` |
| `results/models/{model_id}.metadata.json` | Hyperparameters, class weights, seeds, fit populations and timing |

Arrays are float32, finite, row-normalised and column-aligned to `classes.json`. Prediction CSVs contain `pair_key`, local `row`, `feature_row_index`, predicted class/index, confidence and OOF fold where relevant. Metadata includes row/index hashes and fold-level provenance.

**For stacking:** use train OOF probabilities to fit the meta-learner; use dev probabilities to tune/select meta-learner settings; use test probabilities once for final evaluation. Never train a stacker on in-fold train predictions. Check that all base-model arrays refer to the same labelled pair-key sequence before stacking; if not, explicitly align/intersect by pair key and report the resulting population. Never use test labels for fitting or selection.

## 7. Example: load and verify one unimodal contract

```python
import json
import numpy as np
import pandas as pd
from crisismmd.feature_store import load_feature_split

task = "humanitarian"
feature = "text_mpnet"
classifier = "logistic_regression"
model_id = f"{task}__{feature}__{classifier}"

labels = pd.read_csv(f"data/processed/{task}_labels.csv", dtype={"pair_key": str})
classes = json.load(open("results/probabilities/classes.json"))["models"][model_id]
assert classes == [
    "affected_individuals", "infrastructure_and_utility_damage",
    "injured_or_dead_people", "missing_or_found_people",
    "not_humanitarian", "other_relevant_information",
    "rescue_volunteering_or_donation_effort", "vehicle_damage",
]

for split in ("train", "dev", "test"):
    matrix, pair_keys, manifest = load_feature_split(f"features/{feature}/{split}")
    split_labels = labels.loc[labels.source_split == split]
    label_keys = set(split_labels.pair_key)
    expected_keys = [key for key in pair_keys if key in label_keys]
    expected_rows = [i for i, key in enumerate(pair_keys) if key in label_keys]
    aligned = split_labels.set_index("pair_key").loc[expected_keys]
    y = aligned.label_index.to_numpy(dtype=np.int64)
    suffix = "train_oof" if split == "train" else split
    probabilities = np.load(f"results/probabilities/{model_id}_{suffix}.npy", allow_pickle=False)
    predictions = pd.read_csv(f"results/predictions/{model_id}_{suffix}.csv", dtype={"pair_key": str})
    assert predictions.pair_key.tolist() == expected_keys
    assert probabilities.shape == (len(expected_keys), len(classes))
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    assert matrix[expected_rows].shape[0] == len(y)
    assert manifest["row_index_sha256"]
```

Then run `python scripts/verify_person2_contract.py --task humanitarian --feature text_mpnet --classifier logistic_regression`. It writes the machine-readable contract check under `results/tables/ablation_coverage.json` via the shared verifier and prints per-split dimensions/hashes.

## 8. Existing Person 1 evaluation outputs

- `results/evaluation/{model_id}/test_metrics.json` — macro-F1/95% CI, accuracy, weighted-F1, per-class and confusion-matrix values.
- `results/error_analysis/{model_id}/` — per-event macro-F1, top confusions and safe-ID misclassified examples.
- `results/tables/baseline_table.csv` — unimodal results, dimensions and measured timing fields.
- `results/sensitivity/{model_id}/` — optional train-overlap-filtered sensitivity. Keep it separate from official full-test results.

Do not invent missing metric/timing values. The comparison builder writes missing timing evidence as blank/null.

## 9. Current verification and blockers

Latest code-level CI for Chunk 9: [46131826776](https://github.com/gul952/datamining/actions/runs/46131826776), **306 tests**, compileall, `make smoke`, and clean-checkout CLI audit. Earlier 8A/8B CI: [46131431505](https://github.com/gul952/datamining/actions/runs/46131431505), **303 tests**. These runs use synthetic data. Real dataset download, feature extraction, 16 baseline runs, final test metrics, event analysis and overlap sensitivity remain pending the user-run Colab notebooks and generated artefacts.

## 10. Next steps for Person 2

1. Confirm Colab real-data evidence and inspect 2E leakage reports.
2. Run the full 6E baseline suite and 8A contract verifier; resolve any missing outputs before fusion.
3. Build fusion/stacking inputs from train OOF/dev/test probability arrays and verify pair-key/class-order consistency.
4. Conduct missing-modality and complexity analyses using image status sidecars and measured timing metadata.
5. Append fusion/missing-modality/complexity rows to the final integrated comparison table without overwriting Person 1's unimodal results.
6. Keep all real-data findings linked to their manifests and hashes; never cite synthetic CI as empirical performance.
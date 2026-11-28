# DS311 Data Mining — CrisisMMD (Person 1 / Phase 1)

**Project:** Does combining tweet text and attached images improve humanitarian classification enough to justify the additional complexity? Person 1 builds and evaluates the unimodal text/image baselines and hands aligned features/probabilities to Person 2 for fusion and missing-modality work.

## Dataset, scope and licence

- Dataset: CrisisMMD v2.0, [CrisisNLP project page](https://crisisnlp.qcri.org/crisismmd), Hugging Face mirror [`QCRI/CrisisMMD`](https://huggingface.co/datasets/QCRI/CrisisMMD).
- Included configurations: `humanitarian` (primary, eight classes) and `informative` (secondary, binary); all official `train`, `dev`, `test` splits.
- Unit of analysis: tweet-image pair (`pair_key`); pair order in the feature store is authoritative.
- Excluded: `damage` (image-only severity objective).
- Licence: dataset is published under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Give appropriate attribution, link the licence, indicate changes, and share adaptations under the same licence. **NonCommercial** means the dataset and adaptations must not be used for commercial purposes. Review upstream dataset terms and third-party content terms before redistribution. This repository does not include raw images or source annotation exports.
- Instructor approval for using CrisisMMD was confirmed by the user on 2026-11-27.

## Environment

Python 3.11 is used in CI. Create a virtual environment and install the lightweight development/baseline dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-core.txt
```

For Colab/GPU feature extraction and Hugging Face dataset access, install `requirements.txt` instead (includes PyTorch, Torchvision, Sentence Transformers, OpenCLIP, Transformers, Datasets and notebook dependencies). Do not install both files blindly into a constrained local environment. The local environment used to build this code cannot reach `huggingface.co` and has no GPU; actual acquisition, pretrained-weight inference and full feature generation are Colab steps.

## Reproducible execution order

### A. Real dataset acquisition and audit — Google Colab

1. Open `notebooks/04_colab_download_audit.ipynb` from branch `phase1/person1-work` in Colab.
2. Run all cells. It downloads both approved configurations and all official splits, materialises images in the private Drive workspace, creates pair/label tables, runs core and leakage audits, and saves provenance/checksum summaries.
3. Require all six config/split combinations, complete manifests, and `rows_filtered == 0`. Review warnings and the actual dataset revision; do not treat public card expected counts as observed results.

### B. Feature extraction and validation — Google Colab GPU

4. Open `notebooks/04_colab_feature_extraction.ipynb`; use a GPU runtime where available and run all cells.
5. It creates train-only TF-IDF, MPNet 768-d, CLIP 512-d and ResNet-50 2048-d representations for train/dev/test, retains pair order and invalid-row status, validates feature integrity and writes CPU timing evidence.
6. Review the 5A/5B/5C validation report. Require complete status, zero issues and zero filtered rows. Optionally push only derived `features/` artefacts to `phase1/person1-work` using a Colab Secret named `GITHUB_TOKEN` with repository Contents read/write permission. Never paste the token into chat or notebook source/output.
7. See [`docs/04_colab_run_guide.md`](docs/04_colab_run_guide.md) for Drive paths, caching, safety gates and recovery instructions.

### C. Baselines and evaluation — local checkout or Colab

After `data/processed/` and `features/` are available locally (or in the Colab checkout), run:

```bash
python scripts/validate_features.py
python scripts/run_baseline_suite.py
python scripts/verify_ablation_coverage.py
```

The baseline suite defaults to 2 tasks × 4 feature representations × 2 classifiers = 16 experiments. It runs mandatory 5A preflight, selects hyperparameters on dev only, produces five-fold train OOF probabilities, dev probabilities from train-only selected models, and test probabilities from final train+dev refits. Test labels are not used for model selection.

Evaluate final test probabilities and produce per-event/error reports:

```bash
for task in humanitarian informative; do
  for feature in text_mpnet text_tfidf image_clip image_resnet50; do
    for classifier in logistic_regression mlp; do
      model_id="${task}__${feature}__${classifier}"
      python scripts/evaluate_probabilities.py --task "$task" --model-id "$model_id" --split test
      python scripts/analyze_errors.py --task "$task" --model-id "$model_id" --split test
    done
  done
done
```

Then build the comparison table/figures:

```bash
python scripts/build_baseline_table.py
```

Optional robustness analysis, after the real 2E leakage audit exists:

```bash
python scripts/run_overlap_sensitivity.py --task humanitarian --model-id humanitarian__text_mpnet__logistic_regression
```

Run this for each model included in the supplementary sensitivity table. It does not replace official full-test results.

## Key outputs

| Output | Purpose |
|---|---|
| `data/processed/master_pairs.csv` | Shared pair index and event metadata (private local/Drive data; not committed) |
| `data/processed/{task}_labels.csv` | Separate task labels in the official class order |
| `features/{feature}/{split}/` | Hash-verified feature matrix parts and ordered `row_index.jsonl` |
| `results/baseline_suite_manifest.json` | Run settings, input hashes and experiment outcomes |
| `results/probabilities/{model_id}_{train_oof,dev,test}.npy` | Float32 row-normalised probabilities |
| `results/probabilities/classes.json` | Authoritative probability-column order |
| `results/evaluation/{model_id}/test_metrics.json` | Final test metrics and bootstrap CI |
| `results/error_analysis/{model_id}/` | Per-event metrics, top confusions and safe-ID error table |
| `results/tables/baseline_table.csv` | Person 1 unimodal comparison table |
| `results/figures/` | Per-task baseline macro-F1 figures (when Matplotlib is available) |

Read `HANDOFF_PLAN.md`, `PROGRESS.md`, `DECISIONS.md`, and `HANDOFF.md` for the design, checkpoint state, decision log and Person 2 contract. `DEFENSE_QA.md` contains viva preparation.

## Quality gates and limitations

- Official splits are preserved; all joins use `pair_key`, never assumed row numbers.
- Fit preprocessing/scalers and model parameters on train; tune/select on dev; use test once for final reporting.
- Class weights are train-derived. OOF fold class weights and optional scalers are fitted on each fold's fit subset only.
- Raw tweet text, raw images, pretrained weights and secrets must not be committed.
- CI tests and smoke fixtures use synthetic data. They prove code-path behaviour, not empirical CrisisMMD metrics. Do not report performance, event-level patterns, runtime or overlap counts until real Colab data and model runs have completed.
- Person 2 owns multimodal fusion, missing-modality experiments, complexity analysis, integrated final plots and demo. Person 1 supplies validated unimodal features/probabilities and baseline results.

## Quick development checks

```bash
make setup
make test
make smoke
```

See `Makefile` for supported pipeline targets. `make smoke` is offline and uses synthetic fixtures only.

## Person 2 handover

Before fusion, read `PERSON2_START_HERE.md` and `docs/10_handoff_contract.md`. Use `python scripts/verify_person2_contract.py --task humanitarian --feature text_mpnet --classifier logistic_regression` to validate a model's pair-key/class/probability contract. `handoff_manifest.json` records the current source inventory and explicitly pending real feature stores; regenerate it after Colab artifacts are committed with `python scripts/build_handoff_manifest.py`.

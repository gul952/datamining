# Colab run guide — real CrisisMMD acquisition and Person 1 features

This guide is the handoff for the two Colab notebooks. The notebooks are implemented
and their code cells/static safety checks pass CI, but **the real dataset download,
audit, pretrained-model inference, and feature push have not been run by CI**. The
real-data gates below must be completed in Google Colab before claiming end-to-end
results.

## Before starting

Use branch `main`, which now holds all Person 1 code (the earlier `phase1/person1-work` branch was merged into it and deleted). The notebooks clone `main`. Creating the handover tag is still blocked until the real-data gates below pass.
Open the repository in GitHub and use the notebooks in this order:

1. `notebooks/04_colab_download_audit.ipynb`
2. `notebooks/04_colab_feature_extraction.ipynb`

In Colab, select a GPU runtime for the second notebook (Runtime → Change runtime
type → T4 GPU or better). The acquisition/audit notebook may run on CPU.

Mount Google Drive when prompted. The default durable workspace is:

`MyDrive/DS311_CrisisMMD`

This workspace holds the source annotations, materialised images, master tables,
audit reports and resumable model checkpoints. Keep it private to the project
team. It must not be copied into the GitHub repository.

## Notebook 1: acquisition and audit

Run all cells in `04_colab_download_audit.ipynb`.

The notebook clones the working branch, installs the core requirements and
downloads the public `QCRI/CrisisMMD` dataset at its resolved `main` revision.
It requests both approved task configurations (`humanitarian`, `informative`)
and all official splits (`train`, `dev`, `test`) with no row limit. It then:

- saves source annotations and image files under the Drive workspace;
- builds `master_pairs.csv` and separate task-label tables;
- runs the core quality audit and duplicate/leakage audit;
- validates expected configs/splits, manifest checksums and `rows_filtered == 0`;
- saves `colab_acquisition_audit_summary.json` with revision and artifact hashes.

The notebook can reuse a completed run only when source annotation hashes,
master-table input/output hashes, and audit input/output hashes match. If it
detects incomplete or stale outputs, read its error message. Set
`OVERWRITE_EXISTING = True` only when intentionally redownloading/rebuilding,
or use a new Drive workspace. Do not delete the only copy of the source data
until the subsequent feature stage has completed and been reviewed.

**Required evidence:** the notebook finishes successfully; all six config/split
combinations appear; `download_manifest.json`, `master_table_manifest.json`,
`dataset_audit.json`, `leakage_audit.json` and the summary JSON exist; both
audits report zero filtered rows; the resolved dataset revision and all hashes
are retained. Inspect the issue summaries before accepting the dataset.

## Notebook 2: feature extraction and validation

After Notebook 1 passes, run all cells in
`04_colab_feature_extraction.ipynb`.

The notebook reads the same master pair population and preserves the ordered
`pair_key` sequence separately for train, dev and test. It fits the TF-IDF
vocabulary on training text only; dev/test use transform only. It extracts:

| Representation | Model | Dimensions |
|---|---|---:|
| Neural text | `sentence-transformers/all-mpnet-base-v2` | 768 |
| Sparse text | Word TF-IDF, 1–2 grams, max 20,000 features; train fit only | corpus-dependent |
| Primary image | OpenAI CLIP ViT-B/32 via OpenCLIP QuickGELU | 512 |
| Image ablation | Torchvision ResNet-50, `IMAGENET1K_V2` pooled features | 2048 |

Feature matrices and vectorizer artefacts are stored under
`MyDrive/DS311_CrisisMMD/features`; MPNet batch checkpoints are stored under
`MyDrive/DS311_CrisisMMD/checkpoints`. Image-status JSONL sidecars preserve
the pair key and per-image status. The notebook does not filter rows. Invalid
images and empty text preserve their row positions with zero vectors and
metadata; common-pair eligibility is decided later during feature validation.

Before declaring success, confirm the final cell reports that all four feature
representations for all three splits have passed the feature-store integrity,
pair-order, expected-dimension, finite-value, non-zero L2 norm and 90 MiB
per-part checks. Review the CPU timing sample (up to 200 train pairs); timing is
an environment measurement, not a claim about all hardware.

A feature run can reuse completed outputs when their row IDs, model/config
settings, input fingerprints and integrity hashes match. To intentionally
rebuild the full derived feature tree, set `FEATURE_REBUILD = True`. Do this
only when you are ready to recompute all modalities and splits.

## Optional push of derived features to GitHub

The second notebook defaults to trying an optional push. To enable it, create a
Colab Secret named `GITHUB_TOKEN` with access to repository
`gul952/datamining` and **Contents: Read and write** permission. Grant no
additional permissions. Enable notebook access to the Secret when Colab asks.

The notebook reads the token from Colab Secrets, passes it to a temporary
Git askpass process through the environment, deletes the temporary askpass file,
and does not print or persist the token. It stages only `features/` on
`main`; the staging check rejects files outside that directory.
It rejects feature files larger than 90 MiB and refuses image files. It must
never stage `data/`, `data_image/`, raw text, model weights, or credentials.

If the Secret is absent, the notebook records that the push was skipped and
leaves the validated feature outputs in Drive. This is a valid local completion
of extraction, but it is not a GitHub artifact push. Review the staged file
list before approving any push.

## Final acceptance checklist

- [ ] Notebook 1 completed on the full public dataset; all six task/split files and source hashes are recorded.
- [ ] The resolved Hub revision, master-table hashes and both audit summaries are saved.
- [ ] Both audits have `rows_filtered == 0`; issue flags are reviewed and not silently ignored.
- [ ] Notebook 2 completed for train/dev/test and all four feature representations.
- [ ] All feature manifests load successfully and all row indices exactly match the corresponding master `pair_key` order.
- [ ] Expected dimensions, finite values, nonzero-row L2 norms, image status sidecars and 90 MiB part limits pass.
- [ ] CPU timing sample and device/model metadata are saved.
- [ ] Optional GitHub push is verified on `main`, or its intentional skip is recorded.
- [ ] No raw annotation, image, tweet text, model weight or secret file was committed.

Until this checklist has been completed and reviewed, report only that the Colab
workflow is implemented and CI-validated; do not report real-data feature results.

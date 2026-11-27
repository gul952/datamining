# 02B. CrisisMMD dataset acquisition

**Checkpoint:** 2B — robust dataset acquisition  
**Status:** Implementation and offline CI checks passed; real Hub download not executed in the sandbox.  
**Scope boundary:** This checkpoint downloads and exports source annotations. It does not construct the union master table, pair keys, or cross-task/split joins; those are checkpoint 2C.

## What the loader does

- Loads only the approved project configs: `humanitarian` and `informative`; uses the official `train`, `dev`, and `test` splits.
- Checks required columns and reads the exact label order from `dataset.features["label"].names`. It fails clearly on missing metadata or any order mismatch (D25).
- Resolves a requested Hub branch/tag to an immutable dataset commit SHA when the Hub API responds. The resolved revision, dataset fingerprint, and any resolution warning are recorded in the manifest (D26).
- Retries the normal `datasets.load_dataset` route with bounded exponential backoff.
- If that route fails, attempts a filtered Hub snapshot containing JSON annotation files, `data_image/**`, and `README.md`; reads and validates the config-specific ClassLabel mapping from the dataset-card YAML before loading JSON.
- Prefers Hugging Face's undecoded image representation (`{"path": ..., "bytes": ...}`) so images do not need to be decoded simply to export annotations. The materialiser also accepts local path values and decoded PIL images.
- Writes one JSONL file per config/split plus `download_manifest.json`. PIL objects and byte payloads are never placed in JSONL. Image files are written under the local image directory, not committed to Git.
- Records image statuses and source row indices. It intentionally does not create `pair_key` or re-order rows; that belongs to 2C.

## Output contract

```text
data/annotations/
  humanitarian_train.jsonl
  humanitarian_dev.jsonl
  humanitarian_test.jsonl
  informative_train.jsonl
  informative_dev.jsonl
  informative_test.jsonl
  download_manifest.json
data_image/
  ... dataset-relative image paths ...
```

Each JSONL record contains source config/split/row index, event, tweet ID, image ID, original tweet text, source image path, local image path, label index/name, and image materialisation status. The task-specific label remains separate; a shared pair table is made in 2C.

The manifest captures dataset repository, requested and resolved revision, selected configs/splits, loader and image modes, dataset fingerprint where provided, row count, label names, and image status counts. A run with `--max-rows-per-split` is a development sample, not a complete dataset acquisition.

## Commands

Offline smoke test (does not access the Hub and does not create images):

```bash
python scripts/download_data.py --synthetic --output-dir /tmp/crisismmd-synthetic
```

Real acquisition (run in Colab once the notebook workflow is prepared):

```bash
python scripts/download_data.py --output-dir data/annotations --image-root data_image
```

Useful options:

- `--no-materialize-images`: export metadata only; not suitable for feature extraction.
- `--max-rows-per-split 20`: debug a loader on a small sample; never use for final results.
- `--revision <branch-or-commit>`: select a dataset revision; the manifest records the resolved SHA if available.
- `--retries 2 --retry-wait-seconds 2`: bounded retry policy.
- `--overwrite`: explicitly replace existing outputs. By default, output files are protected from accidental overwrite.

## Error handling and safety

- Unsupported configs/splits, missing columns, absent label metadata, and changed label ordering fail before records are exported.
- Missing/empty text is retained as null for the later audit; a non-string text value is an error.
- Missing images and unresolved local files are recorded as statuses rather than silently discarded.
- Absolute image paths and path traversal are rejected. Images never escape the configured image root.
- Real data and downloaded image files are not committed to the repository. Synthetic fixtures are labelled as synthetic in their manifest and must not be reported as CrisisMMD findings.

## Tests and limitations

The offline unit tests use fake Dataset/Hugging Face objects and tiny synthetic records. They cover config/schema/label checks, image byte/path/PIL handling, missing images, retry behaviour, snapshot fallback metadata, revision capture, JSONL export, overwrite protection, and CLI synthetic mode. GitHub Actions run [46055341295](https://github.com/gul952/datamining/actions/runs/46055341295) passed — 20 tests, source compilation, and the synthetic CLI smoke test.

The sandbox cannot resolve `huggingface.co` and has no GPU (D22). Consequently, the real dataset download and actual image cache layout remain unverified here. The loader must be exercised in Colab during the later notebook checkpoints. Synthetic test success is not a real-data audit.

# Feature storage and pair-alignment contract (Checkpoint 4D)

## Scope

Checkpoint 4D defines the reusable feature-store format for Person 1 and Person 2.
It supports both dense neural matrices (MPNet, CLIP, ResNet) and sparse TF-IDF
matrices. It does not contain real CrisisMMD features; extraction and storage
on the real splits remain a Colab run gate.

Implementation: `src/crisismmd/feature_store.py`.

## One split, one ordered row index

The public writer is `write_feature_split(output_dir, matrix, row_ids, ...)`.
The row IDs must be unique, non-empty, and have the same length as the matrix.
The order of `row_ids` is the exact row order of the matrix and is persisted
unchanged as JSON Lines in `row_index.jsonl`.

Use the stable 2C `pair_key` values as row IDs, separately for each official
split. This lets a consumer reconstruct and verify the exact pair-to-feature
mapping rather than relying on filenames or implicit sort order. No join or
sort is performed by the writer.

## Supported matrix formats

| Input | On-disk parts | Loaded representation |
|---|---|---|
| NumPy dense array | `.npy` | NumPy array |
| SciPy sparse matrix | compressed `.npz` | CSR matrix |

Matrices must be two-dimensional, real numeric, finite, and have at least one
feature column. Dense arrays retain their dtype (including float16 where
appropriate). Sparse inputs are canonicalised to CSR and retain their value
dtype. Non-finite values, complex/object data, duplicate/blank row IDs, and
incompatible matrix/index lengths fail before writing.

## Manifests, integrity, and resumability

Each split directory contains:

- `row_index.jsonl`: one JSON string pair ID per feature row.
- `part_00000.npy` (dense) or `part_00000.npz` (sparse), with additional
  numbered parts if required.
- `manifest.json`: schema version, feature name, split, matrix kind/shape/dtype,
  extractor metadata, complete row-index hash, complete matrix content hash,
  exact row ranges, per-part source/file hashes, file sizes, and final status.

The writer uses atomic replacement for data parts, row index and manifest.
After each successfully written/reused part, it updates the manifest, so an
interrupted run leaves a resumable `writing` manifest. Re-running the writer
with identical matrix, IDs, metadata and settings verifies and reuses intact
parts and repairs missing or corrupted ones. Reusing a directory with changed
inputs or settings is rejected: use a new output directory instead of mixing
features from different runs.

`load_feature_split` refuses an incomplete manifest, verifies the row index,
part file hashes and sizes, checks contiguous part ranges/shapes/dtypes, rebuilds
the matrix in order, and finally verifies the reconstructed matrix hash.

## File-size policy

The default per-feature-part size limit is 90 MiB (D12). The writer calculates
row ranges before writing and creates as many parts as necessary. It then checks
the actual on-disk size of every part and refuses to keep any part above the
limit. The row index and manifest are small metadata files and are not counted
as feature parts. An individual feature row that cannot fit below the configured
limit is rejected with an actionable error rather than violating the limit.

## Example

```python
from crisismmd.feature_store import write_feature_split, load_feature_split

# pair_keys must be in precisely the same order as feature_matrix rows.
result = write_feature_split(
    "features/mpnet/train",
    feature_matrix,
    pair_keys,
    feature_name="mpnet",
    split="train",
    extractor_metadata={
        "model_name": "sentence-transformers/all-mpnet-base-v2",
        "embedding_dim": 768,
        "l2_normalized": True,
        "device": "cuda",
        "batch_size": 32,
    },
)

reconstructed, saved_pair_keys, manifest = load_feature_split("features/mpnet/train")
assert saved_pair_keys == pair_keys
assert reconstructed.shape[0] == len(pair_keys)
```

For TF-IDF, pass the SciPy CSR matrix directly to the same writer. Save train,
dev and test as separate split directories; keep the vectorizer itself under
the text-feature artifacts documented in `docs/03_text_preprocessing.md`.

## Tests and verification boundary

Run:

```bash
python -m pytest -q tests/test_feature_store.py
python -m pytest -q tests
```

Synthetic tests cover dense and sparse round-trips, exact row-ID order and
dtype, forced multi-part splitting under small file-size limits, complete
resume, interrupted partial resume, corrupted-part repair, changed-run
protection, row-index and part tamper detection, empty matrices, and invalid
inputs. CI does not claim any real CrisisMMD features or measure the actual
storage footprint until Colab writes the real arrays.

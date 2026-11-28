# 02C. Pair keys, master table and task-label tables

**Checkpoint:** 2C — pair key, master table, and label tables  
**Status:** Implemented and verified in GitHub Actions (34 tests passed). Synthetic fixtures only; no CrisisMMD row counts are claimed.  
**Scope boundary:** This step consumes the 2B JSONL files. It does not perform quality auditing, deduplication across splits by text/image hash, or filtering; those belong to 2D/2E.

## Pair identity

The locked D02 identifier is preserved exactly as:

```python
pair_key = f"{tweet_id}_{image_id}"
```

Both identifiers are treated as strings. A repeated tweet ID with different image IDs therefore creates distinct pair rows. The builder also detects a theoretical ambiguous-key collision where two different (tweet_id, image_id) tuples produce the same concatenated key; it stops rather than merging those records.

## Output files

```text
data/processed/
  master_pairs.csv
  humanitarian_labels.csv
  informative_labels.csv
  master_table_manifest.json
```

### master_pairs.csv

One row per unique pair across selected configs and official splits:

- pair_key, tweet_id, image_id
- shared metadata: event_name, original tweet_text, image_path, image_local_path
- image_statuses: sorted distinct acquisition statuses observed across task exports
- source_configs: deterministic semicolon-separated config membership
- humanitarian_source_split, informative_source_split: each task's independent official split assignment (blank only when the pair is absent from that task)\n- source_split: compatibility/consensus field; blank when task split assignments disagree and not used for task membership in schema version 2
- has_humanitarian_label, has_informative_label: explicit true/false coverage flags

The task label values are intentionally not embedded in the master table.

### Task-specific label tables

humanitarian_labels.csv and informative_labels.csv use the same schema:

| Column | Meaning |
|---|---|
| pair_key | Foreign key to master_pairs.csv |
| source_split | Original official split |
| label_index | Integer class index from 2B's verified ClassLabel mapping |
| label_name | Corresponding class name |

A pair present in only one configuration remains in the master table and in only that configuration's label table. This is intentional missing-task-label coverage, not a row to discard. Each task's label table remains independent.

## Integrity rules

- Exact repeated rows within one task/split are collapsed and counted in the manifest.
- Repeated pair keys with different task labels are rejected.
- A pair assigned to more than one official split **within the same task config** is rejected. Different official splits across humanitarian and informative are permitted and preserved independently; no first-row-wins or arbitrary split selection is used.
- Shared pair metadata disagreement across task configs is rejected. Image materialisation status is accumulated as a sorted set because a shared image may have been written by the first task export and found already present by the second.
- If the string key collides for two different ID tuples, the build fails with a collision diagnostic.
- All source files are parsed and checked before any output table is written. Missing source files, malformed JSON, path traversal and inconsistent source config/split metadata fail with file/line context.
- Master rows are deterministically sorted by the earliest of their task-specific split ranks, then event, tweet ID, image ID and pair key. Task label rows are sorted using their own official split, then event and pair identity. CSV column order is fixed.\n- Shared feature stores use the union of rows assigned to each split by either task. Consequently, a pair can appear in more than one feature split folder; each task's labels remain assigned to exactly one official split.
- Existing outputs are protected unless --overwrite is passed.

The schema-v2 manifest contains source file SHA-256 hashes and row counts, duplicate counts, unique pair count, cross-task overlap, missing-label coverage, union feature-pair counts per split, per-task/split label counts, the number of cross-task split disagreements, the split policy, and output file SHA-256 hashes and sizes. GitHub Actions run [46057236586](https://github.com/gul952/datamining/actions/runs/46057236586) passed: compilation, **34 tests**, and the existing synthetic downloader smoke test.

## Run

First create the 2B annotation JSONL exports (real or synthetic). Then run:

```bash
python scripts/build_master_table.py \
  --input-dir data/annotations \
  --output-dir data/processed
```

For an offline synthetic end-to-end check:

```bash
python scripts/download_data.py --synthetic --output-dir /tmp/crisismmd-annotations
python scripts/build_master_table.py \
  --input-dir /tmp/crisismmd-annotations \
  --output-dir /tmp/crisismmd-processed
```

This produces test data only. Its counts must never be presented as CrisisMMD results.

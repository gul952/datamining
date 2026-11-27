# 02A. CrisisMMD data contract and repository reconnaissance

**Checkpoint:** 2A — repository reconnaissance and data-contract lock  
**Status:** Complete for documented metadata and repository inspection  
**Checked:** 2026-11-27  
**Important boundary:** This document records the public Hugging Face dataset metadata and the repository state visible at this checkpoint. It does **not** claim that the real data files have been downloaded, iterated, or audited. Runtime verification belongs to checkpoints 2B–2F.

## 1. Dataset identity and scope

| Item | Contract |
|---|---|
| Dataset | CrisisMMD v2.0 |
| Hugging Face repository | [QCRI/CrisisMMD](https://huggingface.co/datasets/QCRI/CrisisMMD) |
| Configurations in this project | `humanitarian` (primary) and `informative` (secondary) |
| Official splits | `train`, `dev`, `test`; do not reshuffle or silently replace them |
| Out-of-scope configuration | `damage`: image-only damage-severity task, not suitable for the text/image comparison |
| Licence | CC BY-NC-SA 4.0; non-commercial use, attribution and share-alike obligations apply |
| Row meaning | One annotated tweet-image pair, not necessarily one unique tweet |

The dataset card advertises the following split sizes for both project configurations. These are **repository metadata expectations**, not measured results from this checkout.\n\n| Configuration | Train | Dev | Test | Total rows advertised |\n|---|---:|---:|---:|---:|\n| `humanitarian` | 13,608 | 2,237 | 2,237 | 18,082 |\n| `informative` | 13,608 | 2,237 | 2,237 | 18,082 |\n| `damage` (excluded) | 2,468 | 529 | 529 | 3,526 |\n\nThe card's v2.0 summary separately reports 16,058 tweet texts and 18,082 images. Keep that distinction explicit: a row represents an annotated tweet-image pairing, not necessarily a unique tweet, and `tweet_id` alone must not be used as the row key. Do not infer per-split counts of unique tweets from these example counts.

Source: [official CrisisMMD dataset card and schema](https://huggingface.co/datasets/QCRI/CrisisMMD/blob/main/README.md), especially the published `dataset_info` split sizes and `ClassLabel` feature definitions.

## 2. Expected row schema

The official dataset card describes these fields for the `humanitarian` and `informative` configurations:

| Field | Advertised type | Meaning and handling contract |
|---|---|---|
| `event_name` | string | Disaster/event identifier, e.g. `hurricane_maria`. Preserve the original value. |
| `tweet_id` | string | Tweet identifier. Preserve as a string; do not cast to integer. It identifies/group tweets but is not sufficient as a pair-row key. |
| `image_id` | string | Identifier for the image associated with a tweet. Preserve as a string, including suffixes such as `_0`, `_1`, etc. |
| `tweet_text` | string | Original tweet text. Preserve the source text separately from any cleaned derivative. |
| `image_path` | string | Dataset-relative image path. The public viewer shows paths under `data_image/<event>/<date>/...`. Do not assume this relative path is directly readable from the current working directory. |
| `image` | Hugging Face `Image` feature | Image content. By default, Hugging Face Datasets decodes this to a PIL image when a row is indexed. With image decoding disabled, the value is represented as a dictionary containing `path` and `bytes` fields. |
| `label` | `ClassLabel` | Integer class index associated with the configuration-specific label order below. Convert through the dataset feature's class-name mapping; do not assume that raw integer IDs are already strings. |

The [Hugging Face image-loading documentation](https://huggingface.co/docs/datasets/en/image_load) and [Image feature reference](https://huggingface.co/docs/datasets/en/package_reference/main_classes#datasets.Image) describe the decoded-PIL and undecoded path/bytes forms. The loader in 2B must support both forms without losing `image_path` metadata.

## 3. Configuration-specific label order

The Hugging Face dataset card publishes these `ClassLabel` mappings. The order is part of the model/probability contract and must be stored with outputs.

### Primary: `humanitarian`

| Class index | Label name |
|---:|---|
| 0 | `affected_individuals` |
| 1 | `infrastructure_and_utility_damage` |
| 2 | `injured_or_dead_people` |
| 3 | `missing_or_found_people` |
| 4 | `not_humanitarian` |
| 5 | `other_relevant_information` |
| 6 | `rescue_volunteering_or_donation_effort` |
| 7 | `vehicle_damage` |

### Secondary: `informative`

| Class index | Label name |
|---:|---|
| 0 | `informative` |
| 1 | `not_informative` |

The card states that v2.0 removed the earlier “don't know or can't judge” labels and maps the former “not relevant or can't judge” humanitarian label to `not_humanitarian`. Do not invent a ninth class or silently remap class names. The actual loaded dataset's `features["label"]` mapping must be checked in 2B and the observed class values/counts must be checked in 2D.

## 4. Pair identity, alignment and split contract

1. **Unit of analysis:** one image associated with one tweet (the annotated tweet-image pair).
2. **Canonical key:** follow locked decision D02: `pair_key = f"{tweet_id}_{image_id}"`. Both source identifiers remain strings. Verify key uniqueness rather than assuming it.
3. **Multiple images per tweet:** retain each distinct `image_id` as its own pair row; repeated `tweet_id` values are expected and must not be treated as duplicate pair rows by themselves.
4. **Task labels:** humanitarian and informative labels are separate targets. The master pair table is the union of pair keys; task/split label tables refer to it by `pair_key`.
5. **Official split membership:** retain source split names. Detect and report a pair assigned to incompatible splits; never resolve conflicts by arbitrary first-row selection.
6. **Modality alignment:** text and image features must use one shared pair index. A missing or unreadable image is recorded explicitly. The project-wide filtering policy from D05 is applied consistently only after the audit has counted and reported missingness.
7. **Raw versus transformed content:** retain source identifiers, event, path and original tweet text in the processed metadata. Store cleaned text and numerical features as derived artefacts, not replacements for source fields.

## 5. Repository reconnaissance at checkpoint 2A

The branch inspected was `phase1/person1-work` at commit `0aa78f6e796491101ffe899abd0522e821d86171` before the checkpoint 2A changes.

| Area | Observed state | Consequence |
|---|---|---|
| `src/crisismmd/config.py`, `utils.py` | Implemented helpers for configuration/path loading, directory creation, seeding, SHA-256 and JSON I/O | Reuse these; avoid duplicating configuration or utility logic |
| `src/crisismmd/data.py` | Placeholder docstring only | 2B/2C must implement loading and table construction |
| Other `src/crisismmd/*.py` modules | Placeholder docstrings | Implement only in their assigned checkpoints |
| `scripts/` | Only `.gitkeep`; no runnable scripts yet | Makefile commands are planned targets, not currently executable |
| `notebooks/` | Only `.gitkeep`; no notebooks yet | Notebook work remains in 2F and 4E/4F as scoped |
| `data/annotations/`, `data/processed/` | Only `.gitkeep`; no real annotation files committed | No real-data counts or audits can be computed from the current checkout |
| `docs/02_dataset_audit.md` | Placeholder | Audit report is not yet implemented |
| `tests/` | One file, `tests/test_config.py`, containing four tests | No data-schema or dataset-loader tests exist yet |
| `configs/config.yaml` | Dataset name, configs, splits, pair-key template and feature/model settings are already recorded | Preserve these locked settings; validate them against observed data during implementation |
| `README.md` | Short project identification and pointers only | Full setup/run documentation is still a later reproducibility task |
| `Makefile` | Targets refer to scripts that are not present yet | Do not interpret declared targets as proof that the workflow already runs |

No source-code implementation was changed in checkpoint 2A. No new schema helper was necessary: this checkpoint locks the documentation contract; executable schema validation belongs in 2B/2C.

## 6. Items deliberately left for runtime verification

| Item | Why it is not claimed as verified yet | Planned checkpoint |
|---|---|---|
| Actual files and row values returned by `load_dataset("QCRI/CrisisMMD", config)` | The project checkout contains no annotation files and this checkpoint did not run the data loader | 2B |
| Exact `Dataset.features` metadata and runtime Python types | The public card defines the expected schema; actual installed-library output must be observed | 2B |
| Whether all 18,082 expected rows load and whether split counts match the card | Metadata counts are not a substitute for a real load | 2B/2D |
| Pair-key uniqueness and duplicate/multi-image patterns | Requires examining every real annotation row | 2C/2E |
| Cross-task pair overlap and split consistency | Requires joining the two real configs | 2C/2E |
| Missing/empty text, missing/corrupt images, class imbalance and per-event counts | Requires iterating the downloaded records and image files | 2D |
| Exact location and availability of image files after download | The card documents both `image_path` and `image`; cache/path resolution depends on the loader mode and dataset version | 2B/4A |
| Immutable dataset revision/hash used for the final run | Must be captured by the acquisition code and written to the run manifest | 2B |

## 7. Acceptance checklist

- [x] Inspected repository tree, source modules, tests, configuration, Makefile, docs and data directories.
- [x] Verified advertised field names, types, configuration names, split names, class order and split counts against the official dataset card.
- [x] Verified Hugging Face's documented image decoding behaviour and undecoded path/bytes representation.
- [x] Documented the expected data contract and the repository implementation gap list.
- [x] Kept runtime-only claims explicitly pending; did not fabricate data audit numbers.
- [ ] Real loader behaviour and exact dataset revision verified — intentionally deferred to 2B.
- [ ] Real row-level alignment, overlap and split checks completed — intentionally deferred to 2C/2E.

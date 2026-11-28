# CrisisMMD dataset audit report (Chunk 2)

**Status:** Consolidated report and integrated notebook are complete. CI run [46060272485](https://github.com/gul952/datamining/actions/runs/46060272485) passed compilation, **48 tests**, the notebook synthetic-fixture integration test and the synthetic acquisition smoke test. **Real-data execution remains pending.** No row counts, quality rates, duplicate rates or leakage counts in this report are presented as measured CrisisMMD results.

## 1. Purpose and audit boundary

The audit establishes whether the tweet-image pair population, labels, modalities and official splits are coherent enough to proceed to feature extraction. It is intentionally diagnostic: it records evidence and recommends review; it does not rewrite annotations, deduplicate pairs, change official split membership or remove examples.

The project uses CrisisMMD v2.0 (Hugging Face mirror `QCRI/CrisisMMD`) under the published CC BY-NC-SA 4.0 licence. Use is limited to the approved course project scope; preserve attribution and licence/share-alike obligations. Instructor approval for using CrisisMMD was confirmed by the user on 2026-11-27.

| Contract item | Locked project choice |
|---|---|
| Primary task | 8-class humanitarian category classification |
| Secondary task | Binary informative / not_informative classification |
| Included source configurations | `humanitarian`, `informative` |
| Excluded configuration | `damage` (image-only severity task; outside this text-image classification comparison) |
| Official splits | `train`, `dev`, `test`; preserve names and membership |
| Unit of analysis | One annotated tweet-image pair |
| Pair identity | `pair_key = f"{tweet_id}_{image_id}"`, retaining source identifiers as strings |
| Multi-image tweets | Keep distinct image pairs; repeated tweet IDs alone do not mean duplicate pair rows |

The public dataset card's split sizes (18,082 rows in each of the two included configurations: 13,608 train, 2,237 dev, 2,237 test) are *metadata expectations*, not local observations. The card separately describes 16,058 tweet texts and 18,082 images; those numbers are not interchangeable with the number of unique tweet-image pair rows. See [the data-contract record](02_data_contract.md) for fields and class-index order.

## 2. Audit stages and evidence

| Stage | Checks performed | Machine-readable outputs |
|---|---|---|
| 2A — data contract | Source/configuration scope, official split names, schema, class order, licence, tweet-image unit and pair-key rules | [02_data_contract.md](02_data_contract.md) |
| 2B — acquisition | Required-field and published ClassLabel order validation, bounded retries, JSONL annotations, safe image materialisation, source revision/provenance manifest | [02_data_acquisition.md](02_data_acquisition.md); `data/annotations/download_manifest.json` |
| 2C — pair tables | Deterministic master pair table, separate task-label tables, duplicate/conflict checks, coverage flags, source-table hashes | [02_pair_tables.md](02_pair_tables.md); `master_pairs.csv`, `humanitarian_labels.csv`, `informative_labels.csv`, `master_table_manifest.json` |
| 2D — core quality | Missing/empty/whitespace text, text lengths, image-path safety and availability, image decode/dimensions/tiny images, class/event distributions, pair/label alignment | [02_core_dataset_audit.md](02_core_dataset_audit.md); `results/audit/` |
| 2E — duplicates/leakage | Repeated tweet IDs, normalised text, exact-image MD5, cross-split pHash candidates, pair overlap across tasks, duplicate/conflicting labels, class mapping and split consistency, retweet/short-text/language heuristics | [02_leakage_audit.md](02_leakage_audit.md); `results/leakage_audit/` |

### 2D denominator rules

The 2C master table is the pair-population denominator. 2D writes one `pair_quality.csv` and one `image_quality.csv` row per master row and reports `rows_filtered = 0`. The text-quality denominator is all master pairs in each split/event group; length statistics are calculated on nonempty text only, while missing and whitespace-only counts remain visible. Image decode status is counted over all master pairs; image-dimension quality has a separate denominator covering only successfully decoded images.

Class counts are grouped by task, official split and event. Expected classes with zero observations are emitted. Event shares use the full master-pair count in the split as denominator. The 2C master schema contains no date/timestamp, so temporal distribution is explicitly unavailable; tweet IDs are not interpreted as dates.

The default tiny-image definition is a successfully decoded image whose shorter side is below 32 pixels (D28). The threshold is configurable; it is a diagnostic only and never filters a row.

### 2E identity and leakage rules

- Text duplicate identity is a conservative normalised form: Unicode NFKC, case-folding, URL/@mention removal, punctuation-to-space and whitespace collapse. It is a duplicate-detection key, not the future model-cleaning pipeline.
- Image MD5 identifies byte-identical files. pHash candidates use Hamming distance `<= 4` by default (configurable from 0 to 4); candidates require visual review and are not proof of duplicate content.
- Tweet-ID or content groups spanning official splits **within the same task** are leakage candidates. The same pair may legitimately be train for one task and dev/test for the other; that cross-task difference is tracked separately and is not itself leakage. Repeated tweet IDs within or across splits must be interpreted together with distinct image IDs because one tweet may contain multiple attached images.
- Cross-task `pair_key` overlap between humanitarian and informative labels is expected: they are separate prediction targets on a shared pair population, not conflicting labels.
- The short-text threshold defaults to fewer than 3 normalised words. Possible non-English text uses a non-ASCII alphabetic-character-share heuristic (>20%) only; it is **not** language identification. Retweet marker, short-text and language flags are informational.

## 3. Issue severity and handling matrix

This table defines report-level handling guidance. The CSV issue rows preserve the exact detector type, severity, affected keys and details for review.

| Severity | Finding / detector | Meaning | Required handling |
|---|---|---|---|
| High — block feature release pending resolution | Pair key duplicated in master; task label key absent from master; duplicate/conflicting task labels; invalid label index/name; label/master split mismatch | Structural identity or target contract is inconsistent | Return to source annotations / 2C builder; resolve deterministically from source evidence; never pick a label or split arbitrarily |
| High — investigate before modelling | Repeated tweet ID, normalised-text duplicate, exact-image duplicate or pHash candidate spans official splits | Potential train/dev/test contamination | Inspect affected pair keys and source rows; retain official splits in the audit; document confirmed leakage and perform the planned dedup-sensitivity analysis separately |
| Review — investigate | Duplicate tweet ID, text or exact image only within a single split | Possible repeated content; tweet IDs may legitimately have multiple image pairs | Inspect group membership, image IDs and context; do not automatically merge or delete |
| Warning — quantify and document | Null/empty/whitespace text, missing or unsafe image path, missing file, corrupt/unreadable image, tiny dimensions, missing task coverage or table-alignment warning | Modality or annotation quality may limit usable rows | Report numerator and denominator; retain rows in audit outputs; apply the project-wide usable-row policy consistently only in later feature construction |
| Informational — retain and disclose | Retweet marker, very short text, possible non-English heuristic | Text may be atypical for the selected encoder or language assumptions | Retain; document limitation and consider a later sensitivity analysis; do not claim language classification from the heuristic |

**Cross-task overlap is not an issue by itself.** The summary count is useful for verifying the intended shared-pair design. A conflict means duplicate rows within a task carry multiple labels, or one task's label table disagrees with the master split/class contract.

## 4. Run the complete audit

From the repository root, install the lightweight dependencies and build the pair tables before running the audit:

```bash
python -m pip install -r requirements-core.txt
python scripts/download_data.py
python scripts/build_master_table.py
python scripts/audit_dataset.py
python scripts/audit_leakage.py
```

The two audit commands write to `results/audit/` and `results/leakage_audit/`. They refuse to overwrite existing files unless `--overwrite` is supplied. For repeatable runs, record the configured tiny-image threshold, pHash threshold and short-text threshold alongside the audit outputs. The integrated [02_dataset_audit.ipynb](../notebooks/02_dataset_audit.ipynb) runs both audit functions, displays compact summary tables and links the generated artefacts. It expects an existing 2C master table and both task-label CSVs; it does not download data.

Generated outputs include:
- 2D: `pair_quality.csv`, `text_quality.csv`, `image_quality.csv`, `event_counts.csv`, `class_counts.csv`, `alignment_checks.csv`, `dataset_audit.json`.
- 2E: `duplicate_entities.csv`, `leakage_issues.csv`, `label_consistency.csv`, `leakage_audit.json`.

JSON summaries include denominators, issue counts, configured thresholds and SHA-256 provenance for audit inputs/outputs. Do not commit raw images, model weights, secrets or bulk generated data. Review any report extracts for privacy/licence suitability before sharing.

## 5. Current verification and real-data results

| Evidence | State |
|---|---|
| 2D unit and synthetic-fixture tests | Passed in CI (39 total tests at that checkpoint) |
| 2E duplicate/leakage/label fixtures | Passed in CI (45 total tests after 2E integration) |
| Notebook format and synthetic execution | Passed: notebook validates; its 2D/2E cells execute against synthetic 2C tables in CI (included in 48 passing tests) |
| Real CrisisMMD download and image materialisation | **Pending user-run Colab / network-enabled environment** |
| Real master pair counts, class/event distributions, missingness, image decode rates, duplicates and cross-split leakage | **Pending execution on real files; no values are claimed here** |
| Timestamp distribution | Not available in the locked 2C master schema |

All synthetic fixtures intentionally contain examples of missing/corrupt/tiny images, repeated tweet IDs, normalised-text collisions, cross-split image duplicates, malformed labels and split mismatches. They demonstrate that the code paths identify injected cases; synthetic counts are not dataset findings and must not appear as CrisisMMD results.

The sandbox used for implementation has no GPU and cannot reach `huggingface.co` (D22). Real data must be acquired in the Colab workflow, then 2C table construction and both audits must be rerun against that acquisition. Only after the manifests, source hashes and output denominators are checked may the pending real-data cells in the project report be populated.

## 6. Interpretation checklist before feature extraction

- [ ] Confirm acquisition manifest identifies `QCRI/CrisisMMD`, the expected configs/splits and a completed status; record the immutable resolved revision if available.
- [ ] Confirm each 2C source table and the master/label-table row counts and hashes.
- [ ] Review all high-severity 2E issues; explain expected multi-image tweet IDs and cross-task pair overlap.
- [ ] Quantify 2D missingness and image usability with explicit denominators; do not hide missing modalities by dropping rows during audit.
- [ ] Preserve official split membership. If confirmed leakage motivates sensitivity filtering, implement it as a separate, documented evaluation view.
- [ ] Keep all real-data findings pending until the real acquisition and audit outputs are produced and reviewed.

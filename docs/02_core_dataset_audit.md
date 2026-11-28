# 2D. Core dataset-quality audit

**Checkpoint:** 2D — core dataset audit  
**Implementation status:** Core audit and synthetic-fixture tests implemented; GitHub Actions run [46058481506](https://github.com/gul952/datamining/actions/runs/46058481506) passed compilation, 39 tests and the synthetic acquisition smoke test. The real CrisisMMD audit is pending real-data acquisition in Colab.  
**Scope boundary:** This checkpoint audits text/image quality, class/event distributions, and table alignment. It does not find duplicate or leakage cases (2E), filter rows, produce final audit interpretation, or integrate the notebook/report (2F).

## Run

Build the 2C tables first, then run:

\`\`\`bash
python scripts/audit_dataset.py \
  --processed-dir data/processed \
  --image-root data_image \
  --output-dir results/audit
\`\`\`

The Makefile already exposes this as \`make audit\`. The default tiny-image threshold is **32 pixels on the shorter side**; override it using \`--tiny-threshold N\`. A decoded image is flagged tiny only when \`min(width, height) < N\`; the audit never filters it. Use \`--overwrite\` only when intentionally replacing an earlier run.

## Outputs

All files are generated locally under the requested output directory and are not committed as dataset outputs.

| File | Contents and denominator |
|---|---|
| \`pair_quality.csv\` | One row for every master pair; text missing/whitespace indicators and lengths, source paths, decoded image status/dimensions, and task-coverage flags. Raw tweet text is not copied into this report table. |
| \`text_quality.csv\` | Counts and character/whitespace-word length summaries by task, that task's official split, and event. A pair may contribute to different split groups for the two tasks. \`denominator\` is every pair assigned to that task/split/event group. Length statistics use nonempty text only; missing and whitespace-only rows remain in the counts. |
| \`image_quality.csv\` | One row per master pair; original/local paths, acquisition status, safe resolved relative path, file existence, decode outcome, dimensions, and tiny-image status. |
| \`event_counts.csv\` | Event counts by task and that task's official split; \`split_denominator\` is all master pairs in that split and \`share_of_split\` is the event fraction. |
| \`class_counts.csv\` | All expected classes, including zero-count classes, by task/split/event. Each denominator is the number of matching task-label rows in that task/split/event group. Unexpected label values are retained as explicit rows. |
| \`alignment_checks.csv\` | Master key uniqueness, task label foreign-key coverage, task split agreement, label key uniqueness, ClassLabel index/name agreement, and master coverage-flag agreement. Non-matching checks are reported as warnings; source rows are not altered. |
| \`dataset_audit.json\` | Dataset-wide denominators, text/image summaries, task-label coverage, alignment check records, input hash, CSV output hashes/sizes, configured tiny threshold, and availability of temporal metadata. |

### Interpretation details

- The master table is the unique pair population denominator. Text and event distributions are separately grouped by each task's official split. The audit writes one pair-quality and one image-quality row for every input master row, including pairs with missing text or images. \`rows_filtered\` is always zero.
- Image decode statuses are \`decoded\`, \`missing_path\`, \`missing_file\`, \`unsafe_path\`, or \`corrupt_or_unreadable\`. For decoded files, a separate quality status is \`tiny\` or \`usable_dimensions\`. The dimension-quality denominator covers decoded images only; the decode-status denominator covers every master pair.
- Tiny means a shorter image dimension below the configured threshold. It is a diagnostic flag, not a deletion rule.
- The 2C CSV serialisation represents null and empty text fields identically. These are therefore counted together as a null/empty field; whitespace-only strings are reported separately. Text statistics are calculated only on nonempty text.
- Class shares are within each task/split/event label population. Expected labels with zero rows are emitted so absent classes are visible rather than omitted.
- The published 2C master-table schema contains \`event_name\` but no timestamp/date column. Temporal distribution is explicitly marked unavailable; tweet IDs are not interpreted as timestamps.
- Alignment failures are findings, not an instruction to silently fix, deduplicate, or drop rows. Duplicate/leakage analysis is reserved for 2E.

## Synthetic verification and real-data status

The tests create temporary synthetic CSVs and PIL images covering valid, tiny, corrupt, missing and pathless image cases; empty and whitespace-only text; zero-count classes; event denominators; task alignment warnings; unsafe paths; CLI execution; and overwrite protection. These fixtures verify code behaviour only.

**No real CrisisMMD row counts, class distributions, image-quality rates, or temporal findings are claimed here.** The sandbox cannot fetch the Hugging Face dataset. Run the acquisition, 2C table builder, and this audit on the real dataset in Colab before using any figures in the report or presentation. Keep generated raw-data-dependent CSVs out of Git unless explicitly reviewed for licence, privacy and repository-size constraints.

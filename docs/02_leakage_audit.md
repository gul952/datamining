# Checkpoint 2E — duplicate, leakage and label-consistency audit

## Scope and run

Run after 2C master-table construction and 2D quality audit:

```bash
python scripts/audit_leakage.py
```

Outputs are written to `results/leakage_audit/` (refuses overwrite unless `--overwrite`):
- `duplicate_entities.csv`: repeated tweet IDs, normalised text hashes and exact image MD5 entities.
- `leakage_issues.csv`: issue-level findings, severity, affected pair keys, split/task membership and recommended handling.
- `label_consistency.csv`: every task-label row checked against the locked class index/name mapping.
- `leakage_audit.json`: denominators, issue counts, thresholds, source hash and output hashes.

## Detection contract

- Text duplicate normalisation uses Unicode NFKC, case-folding, URL and @mention removal, punctuation-to-space and whitespace collapse. This is a diagnostic key, not the model's preprocessing contract.
- Image MD5 identifies byte-identical files. Perceptual hashes use Pillow + ImageHash pHash; cross-split candidates at Hamming distance `<= 4` are reported (configurable from 0 to 4). Candidate blocking is guaranteed complete within that bound. Candidates require visual review; near-hash matches are not proof of identical content.
- Repeated tweet IDs, normalised text and exact-image groups are marked as split leakage only when their members cross train/dev/test **within the same task**. Issue `splits` values are task-qualified (for example, `humanitarian:train;informative:dev`) so a split difference between the two tasks is not mistaken for leakage. Official task splits are never changed.
- Shared `pair_key` membership across humanitarian/informative label tables is expected and counted. A pair may also have different official splits in the two task configs; that is preserved in the master table and is not, by itself, a leakage finding. Task labels are different targets and are not compared as if their class spaces were interchangeable.
- Duplicate task rows, conflicting labels, invalid class index/name mappings, orphan label keys absent from the master table, and label/master split mismatches are flagged.
- Retweet markers, very short text (default fewer than 3 normalised words), and possible non-English text are informational flags. The language heuristic is non-ASCII alphabetic share >20%; it is not language identification.
- No source row is deleted, deduplicated or rewritten. A future dedup-sensitivity evaluation is a separate analysis; this checkpoint only reports candidates.

## Interpretation and limits

A repeated tweet ID can be expected where a tweet has multiple attached images; interpret alongside pair keys and image IDs. Normalised text collisions can arise from generic short messages. pHash collisions are candidates, not ground truth. Humanitarian and informative pair overlap—and different split assignment for the same pair across those tasks—is normal by design. Cross-split leakage requires a train/test (or train/dev) crossing within one task.

CI fixtures deliberately create repeated IDs, normalised-text collisions, byte-identical images in different splits, retweets, short/non-English text, duplicate/conflicting labels and split mismatches. These tests prove detection code paths only. They are **not CrisisMMD leakage counts**. Real counts require the Colab acquisition/image-materialisation run and execution on the resulting files.

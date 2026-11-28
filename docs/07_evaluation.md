# 07 — Baseline evaluation

## 7A — Core metrics and confidence intervals

Implementation: `src/crisismmd/evaluation.py`; CLI: `scripts/evaluate_probabilities.py`; tests: `tests/test_evaluation.py`.

The evaluator computes accuracy, macro-F1, weighted-F1, per-class precision/recall/F1/support and a fixed-order confusion matrix. All metrics use the 6A locked class order, including classes absent from a particular evaluation split or never predicted. Undefined per-class metrics use zero-division=0 and remain visible rather than silently dropping classes.

The primary uncertainty estimate is a seeded, stratified percentile bootstrap over the observed true classes. Each observed class is resampled with replacement at its original support size; macro-F1 is recomputed over the full declared class order on each of the default 1,000 replicates. This preserves observed class proportions and avoids replicates with zero support for a class that is present. A declared class absent from the evaluated sample remains in the macro average with zero F1; the bootstrap does not fabricate examples for it. The 95% interval uses the 2.5th and 97.5th percentiles. The bootstrap seed defaults to 42 and is persisted.

Evaluation joins the task label CSV to the saved prediction index by exact ordered `pair_key`, and refuses duplicate, missing or reordered keys before reading positional probabilities. The evaluator accepts only `dev` or `test`; final test metrics should be generated once for the chosen final reporting run. It writes JSON metrics, per-class CSV, labelled confusion-matrix CSV and bootstrap-score CSV. Reports contain safe pair-key hashes and artifact hashes, not tweet text or image contents.

Run the final test evaluation for one model:

```bash
python scripts/evaluate_probabilities.py \
  --processed-dir data/processed \
  --results-dir results \
  --task humanitarian \
  --model-id humanitarian__text_mpnet__logistic_regression \
  --split test
```

Use `--split dev` for development diagnostics; `--bootstrap 1000 --seed 42` are the defaults.

Verification: branch-head CI run [46130587712](https://github.com/gul952/datamining/actions/runs/46130587712), commit `7583794d90d6438cdb3752e90d1ad7fabde32bb2`, passed compileall, **291 tests**, and synthetic acquisition smoke test. Unit tests include hand-calculated metrics, absent predicted/true classes, deterministic stratified bootstrap, strict pair-key alignment and report persistence. These are synthetic tests; real test metrics remain pending the Colab data/features and baseline runs.

## 7B — Per-event metrics and error analysis

Implementation: `src/crisismmd/error_analysis.py`; CLI: `scripts/analyze_errors.py`; tests: `tests/test_error_analysis.py`.

The analysis joins task labels and predictions by exact ordered `pair_key`, then maps each pair to `event_name` from the shared master pair table. It computes macro-F1, support, correct and error counts for each event. The macro-F1 uses the full task class order, so absent classes remain explicit zero-F1 contributions; small event groups are retained and clearly labelled with their sample count.

The report also ranks the most frequent true-class/predicted-class confusions and lists misclassified examples with only safe identifiers (`pair_key`, event name), true/predicted class and confidence. It never exports tweet text, image paths or image contents. Outputs are per-event CSV, top-confusions CSV, misclassified-pairs CSV and a JSON summary under `results/error_analysis/{model_id}/`.

Run after 7A for dev diagnostics or the final test report:

```bash
python scripts/analyze_errors.py \
  --processed-dir data/processed \
  --results-dir results \
  --task humanitarian \
  --model-id humanitarian__text_mpnet__logistic_regression \
  --split test
```

Verification: branch-head CI run [46130899924](https://github.com/gul952/datamining/actions/runs/46130899924), commit `339b68d4162ce41809062806e68ee27c8035d459`, passed compileall, **295 tests**, and synthetic acquisition smoke test. Tests cover per-event groups including one-row events and absent classes, top confusions, safe-ID-only misclassified reports, artifact persistence and pair-key validation. Results are synthetic-code-path tests; real per-event findings require Colab features and baseline predictions.
